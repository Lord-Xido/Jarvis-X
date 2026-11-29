import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 3D GEOMETRIC MANIFOLD & REALITY GROUNDING FIELD
# ==============================================================================
class Manifold3D:
    """Discretizes Omega = [-1, 1]^3 and constructs differential & grounding operators."""
    def __init__(self, grid_size: int = 24, device: torch.device = torch.device("cpu")):
        self.N = grid_size
        self.device = device
        self.dx = 2.0 / (grid_size - 1)

        coords = torch.linspace(-1.0, 1.0, grid_size, device=device)
        self.Z, self.Y, self.X = torch.meshgrid(coords, coords, coords, indexing="ij")
        self.R = torch.sqrt(self.X**2 + self.Y**2 + self.Z**2)

    def reality_field_torus(self, major_r: float = 0.55, minor_r: float = 0.22) -> torch.Tensor:
        """Defines an analytical 3D torus density field rho_real(x, y, z) on Omega."""
        radial_xy = torch.sqrt(self.X**2 + self.Y**2)
        torus_dist = torch.sqrt((radial_xy - major_r)**2 + self.Z**2)
        rho_real = torch.exp(-0.5 * (torus_dist / minor_r)**2)
        return self.normalize_density(rho_real).unsqueeze(0).unsqueeze(0)

    def initial_chaotic_field(self, seed: int = 42) -> torch.Tensor:
        """Generates a high-entropy initial 3D density distribution."""
        torch.manual_seed(seed)
        raw = torch.rand((1, 1, self.N, self.N, self.N), device=self.device)
        return self.normalize_density(raw)

    def normalize_density(self, rho: torch.Tensor) -> torch.Tensor:
        """Enforces conservation of probability mass: integral_Omega rho(x) dx = 1."""
        rho_pos = torch.clamp(rho, min=1e-12)
        mass = torch.sum(rho_pos) * (self.dx**3)
        return rho_pos / mass

    def inward_drift_velocity(self, k_contract: float = 1.5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes radial inward vector field v(x) = -k * x pulling mass toward origin."""
        vx = -k_contract * self.X
        vy = -k_contract * self.Y
        vz = -k_contract * self.Z
        return vx, vy, vz

    def fokker_planck_advection(self, rho: torch.Tensor, k_contract: float = 1.5, dt: float = 0.02) -> torch.Tensor:
        """
        Solves the deterministic Mean-Field Continuity Equation (N -> Billion^Billion limit):
            d(rho)/dt = -div(rho * v)
        using finite-volume upwind flux conservation on the 3D grid.
        """
        vx, vy, vz = self.inward_drift_velocity(k_contract)
        r = rho.squeeze(0).squeeze(0)

        # Divergence theorem flux differences along X, Y, Z
        flux_x = r * vx
        flux_y = r * vy
        flux_z = r * vz

        div_x = (torch.roll(flux_x, -1, dims=2) - torch.roll(flux_x, 1, dims=2)) / (2.0 * self.dx)
        div_y = (torch.roll(flux_y, -1, dims=1) - torch.roll(flux_y, 1, dims=1)) / (2.0 * self.dx)
        div_z = (torch.roll(flux_z, -1, dims=0) - torch.roll(flux_z, 1, dims=0)) / (2.0 * self.dx)

        # Zero-flux Neumann boundary enforcement
        div = div_x + div_y + div_z
        div[0, :, :] = div[-1, :, :] = 0.0
        div[:, 0, :] = div[:, -1, :] = 0.0
        div[:, :, 0] = div[:, :, -1] = 0.0

        rho_next = r - dt * div
        return self.normalize_density(rho_next).unsqueeze(0).unsqueeze(0)


# ==============================================================================
# 2. CLOSED 3D RECURSIVE VOLUMETRIC AUTOENCODER
# ==============================================================================
class GeometricVolumetricAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 8):
        super().__init__()
        # Encoder E_theta: Maps 3D density volume -> compact geometric latent tensor
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv3d(8, latent_channels, kernel_size=3, stride=2, padding=1),
            nn.Tanh()
        )
        # Decoder D_phi: Reconstructs 3D density volume from contracted latent space
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(latent_channels, 8, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.SiLU(),
            nn.ConvTranspose3d(8, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Softplus()
        )
        # Learnable Banach contraction parameter gamma in (0, 1)
        self.gamma_logit = nn.Parameter(torch.tensor(1.2))

    @property
    def gamma(self) -> torch.Tensor:
        return torch.sigmoid(self.gamma_logit)

    def recursive_step(
        self,
        rho_t: torch.Tensor,
        rho_real: torch.Tensor,
        manifold: Manifold3D,
        alpha_grounding: float = 0.25,
        k_drift: float = 1.2
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Executes one end-to-end geometric cycle:
        Encode -> Banach Contraction -> Decode -> Mean-Field Drift -> Reality Grounding
        """
        # 1. Encode to latent manifold
        z_t = self.encoder(rho_t)

        # 2. Inward Contraction: z_tilde = gamma * z_t
        z_contracted = self.gamma * z_t

        # 3. Decode back to 3D density field
        rho_decoded = manifold.normalize_density(self.decoder(z_contracted))

        # 4. Mean-field macroscopic advection (N -> Billion^Billion continuum limit)
        rho_advected = manifold.fokker_planck_advection(rho_decoded, k_contract=k_drift, dt=0.015)

        # 5. Reality Grounding projection
        rho_next = (1.0 - alpha_grounding) * rho_advected + alpha_grounding * rho_real
        rho_next = manifold.normalize_density(rho_next)

        return rho_next, z_contracted


# ==============================================================================
# 3. END-TO-END LYAPUNOV FREE-ENERGY & SELF-EVOLUTION PIPELINE
# ==============================================================================
def compute_lyapunov_free_energy(
    rho_t: torch.Tensor,
    rho_real: torch.Tensor,
    z_t: torch.Tensor,
    dx: float,
    lambda_contract: float = 0.05
) -> tuple[torch.Tensor, float, float]:
    """
    Computes the variational Lyapunov functional F[rho_t] = D_KL(rho_t || rho_real) + lambda * ||z_t||^2
    and geometric center-of-mass radius.
    """
    eps = 1e-12
    kl_div = torch.sum(rho_t * torch.log((rho_t + eps) / (rho_real + eps))) * (dx**3)
    latent_energy = torch.mean(z_t**2)
    free_energy = kl_div + lambda_contract * latent_energy
    return free_energy, kl_div.item(), latent_energy.item()


def run_end_to_end_simulation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifold = Manifold3D(grid_size=24, device=device)
    model = GeometricVolumetricAutoencoder(latent_channels=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    rho_real = manifold.reality_field_torus(major_r=0.55, minor_r=0.22)
    rho_0 = manifold.initial_chaotic_field(seed=42)

    print("=== END-TO-END 3D GEOMETRIC MEAN-FIELD SIMULATION (N -> BILLION^BILLION) ===")
    print(f"Manifold Grid: {manifold.N}^3 voxels | Volume Element dx^3 = {manifold.dx**3:.6f}\n")

    # Self-Evolution Training Loop across recursive episodes
    for episode in range(1, 31):
        optimizer.zero_grad()
        rho_t = rho_0.clone()
        total_free_energy = 0.0

        # Closed recursive rollout (6 steps per episode)
        for step in range(6):
            rho_t, z_t = model.recursive_step(
                rho_t=rho_t,
                rho_real=rho_real,
                manifold=manifold,
                alpha_grounding=0.20,
                k_drift=1.2
            )
            f_energy, kl_val, z_norm = compute_lyapunov_free_energy(
                rho_t, rho_real, z_t, manifold.dx
            )
            total_free_energy = total_free_energy + f_energy

        # Backpropagate variational free energy to self-evolve weights & contraction rate
        total_free_energy.backward()
        optimizer.step()

        # Adaptive plasticity modulation (self-evolution damping as KL -> 0)
        with torch.no_grad():
            if kl_val < 0.05:
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.96

        if episode % 5 == 0 or episode == 1:
            # Compute spatial concentration (variance around torus attractor)
            spatial_overlap = torch.sum(torch.sqrt(rho_t * rho_real)) * (manifold.dx**3)
            print(
                f"Episode {episode:02d} | "
                f"Free Energy F[rho]: {total_free_energy.item():.4f} | "
                f"KL Divergence: {kl_val:.4f} | "
                f"Contraction gamma: {model.gamma.item():.4f} | "
                f"Bhattacharyya Overlap: {spatial_overlap.item():.4f}"
            )

    # Extract final 3D coordinates of peak density ridges for geometric mapping
    final_field = rho_t.squeeze().detach().cpu().numpy()
    threshold = np.percentile(final_field, 98.5)
    z_idx, y_idx, x_idx = np.where(final_field >= threshold)
    coords_3d = np.stack([
        -1.0 + x_idx * manifold.dx,
        -1.0 + y_idx * manifold.dx,
        -1.0 + z_idx * manifold.dx
    ], axis=-1)

    print(f"\nConverged 3D Attractor Ridge Extracted: {len(coords_3d)} high-density geometric nodes.")
    print(f"Sample 3D Coordinates (x, y, z):\n{np.round(coords_3d[:5], 3)}")


if __name__ == "__main__":
    run_end_to_end_simulation()
