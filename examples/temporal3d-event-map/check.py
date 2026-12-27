"""Run with Python, Playwright and Chromium installed."""
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as api:
    browser = api.chromium.launch()
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(Path(__file__).with_name("index.html").resolve().as_uri())
    page.click("#next")
    assert page.evaluate("state.slice(3)") == [500, 0, 0]
    before = page.inner_text("#address")
    page.click("#fault")
    assert page.inner_text("#status").startswith("Rollback")
    assert before == page.inner_text("#address")
    page.click("#prev")
    assert page.evaluate("state.slice(3)") == [499, 999, 999]
    for width in [390, 1280]:
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.evaluate("""()=>{
      for(let i=0;i<1000;i++){
        const a=initial.map((_,j)=>(i+137*j)%1000);
        if(String(inverse(morton(a)))!==String(a)||String(unpack(pack(a)))!==String(a))return false;
      }
      commit(Array(6).fill(999));
      if(!$('next').disabled||pack(state)!==10n**18n-1n||morton(state)>=1n<<60n)return false;
      try{inverse((1n<<60n)-1n);return false}catch(e){return e instanceof RangeError}
    }""")
    assert not errors, errors
    browser.close()
    print("PASS")
