"""Generate a synthetic 16:9 PDF for regression tests, not the historical frame."""
from pathlib import Path
import fitz

def main():
    path = Path(__file__).with_name("JARVIS-X_80K_virtual_frame.pdf")
    if path.exists():
        print("Existing PDF preserved:", path)
        return
    with fitz.open() as doc:
        p = doc.new_page(width=1920, height=1080)
        p.draw_rect(p.rect, color=None, fill=(0.06, 0.12, 0.20))
        for x in range(0, 1920, 60):
            p.draw_line((x, 0), (x, 1080), color=(0.1, 0.3, 0.5), width=1)
        for y in range(0, 1080, 60):
            p.draw_line((0, y), (1920, y), color=(0.1, 0.3, 0.5), width=1)
        p.draw_line((0, 0), (1920, 1080), color=(0.2, 0.8, 0.9), width=3)
        p.insert_text((60, 80), "JARVIS-X synthetic 80K regression fixture", fontsize=32, color=(1, 1, 1))
        doc.save(str(path))
    print(path)

if __name__ == "__main__":
    main()
