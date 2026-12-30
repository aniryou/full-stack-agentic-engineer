#!/usr/bin/env node
// mathwidth.js: the natural width of formulas, as a browser sets their MathML. Used by tools/book/build_book.py for
// the Apple edition: tools/book/math_fit.py needs to know which display formulas are wider than a phone page.
//
//   node tools/book/mathwidth.js <page.html>
//
// page.html holds one formula in each <div id="f0">, <div id="f1">, ... (pandoc --mathml writes it). The script
// prints one JSON object: {"f0": 12.34, "f1": null, ...}, the width in em of the formula's own font size, or null
// when the div holds no <math> element (pandoc could not convert the TeX).
// Prerequisites: playwright and a Chromium for it (the same as tools/orchestration/render_figures.js).
const path = require('path');
const { chromium } = require('playwright');

async function main() {
  const [pagePath] = process.argv.slice(2);
  if (!pagePath) { console.error('usage: mathwidth.js <page.html>'); process.exit(2); }
  const browser = await chromium.launch();
  // MathML does not wrap, so the viewport only has to be there; a formula is measured by the boxes of its parts
  const page = await browser.newPage({ viewport: { width: 2400, height: 900 } });
  await page.goto('file://' + path.resolve(pagePath));
  const widths = await page.evaluate(() => {
    const out = {};
    for (const div of document.querySelectorAll('div[id]')) {
      if (!/^f\d+$/.test(div.id)) continue;
      const math = div.querySelector('math');
      if (!math) { out[div.id] = null; continue; }
      let left = Infinity, right = -Infinity;
      for (const el of math.querySelectorAll('*')) {
        const box = el.getBoundingClientRect();
        if (box.width > 0) { left = Math.min(left, box.left); right = Math.max(right, box.right); }
      }
      const em = parseFloat(getComputedStyle(math).fontSize);
      out[div.id] = right > left && em > 0 ? Math.round((right - left) / em * 100) / 100 : 0;
    }
    return out;
  });
  await browser.close();
  process.stdout.write(JSON.stringify(widths) + '\n');
}

main().catch((e) => { console.error(e); process.exit(1); });
