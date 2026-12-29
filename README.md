# UltimateBGremover

A free, **privacy-first background remover** that runs entirely in the visitor's browser.
No backend servers, no image uploads, no running costs that scale with traffic.

- AI model (U²-Net, Apache-2.0) runs client-side via ONNX Runtime Web (WebGPU, WASM fallback).
- Static site: deploy to Cloudflare Pages / Netlify / GitHub Pages for free.
- Affiliate slots on the download screen + SEO guide pages = the money.

## Project structure

```
public/
  index.html        # the tool
  app.js            # client-side background removal
  styles.css
  about.html contact.html privacy.html   # required for AdSense + affiliates
  guides/           # SEO landing pages (the pages that rank on Google)
  robots.txt sitemap.xml favicon.svg
LICENSE             # MIT (your code) + note on the Apache-2.0 model
```

Everything is static. There is no build step required for the basic version.

## Run it locally

```bash
cd public
python3 -m http.server 8000
# open http://localhost:8000
```

Use any static server. You need `http://` (not opening the file directly) so the module script and model fetch work.

## Deploy (all free tiers)

Pick one:

- **Cloudflare Pages** (recommended): connect the repo, set build output directory to `public`, no build command.
- **Netlify**: drag-and-drop the `public` folder, or connect the repo with publish dir `public`.
- **GitHub Pages**: serve from `/public` (or move files to root).

## IMPORTANT before you monetize

1. **Model hosting.** The model (`public/models/modnet.onnx`, MODNet quantized, ~6.4 MB) is committed to the repo and served same-origin, so no CORS can block it. The ONNX runtime loads from a public CDN. If you ever swap to a larger model (over Cloudflare Pages' 25 MiB per-file limit), host it on **Cloudflare R2** (free: 10 GB storage, 10M reads/month, $0 egress) and update `MODEL_URLS` in `app.js`.

2. **Fill in the placeholders:**
   - `app.js` → `MODEL_URL` (your R2 URL once self-hosted).
   - `index.html` → affiliate `href="#"` links (Photoroom, Printful/Printify) with your real IDs.
   - `contact.html` → your real email.
   - `robots.txt` / `sitemap.xml` → replace `YOUR-DOMAIN`.

3. **Add AdSense only after** you have the guide pages live and a privacy policy (already included). Single-button tool sites get rejected for "low value content"; the guide pages are there to pass review.

## License note (read this)

This project deliberately avoids `@imgly/background-removal` (AGPL-3.0), which requires you to open-source a commercial site or buy a license. It uses **MODNet (Apache-2.0 / MIT)** instead, which is fine for closed-source commercial use. (Avoid BRIA RMBG-1.4 for a money-making site — it is non-commercial without a paid agreement.)

## Monetization order (fastest to money)

1. Affiliate links on the download screen — earns from visitor #1, no approval needed.
2. AdSense once guide pages rank — needs real traffic.
3. A paid convenience feature later (batch ZIP mode, Chrome extension) — build once Search Console shows demand.
