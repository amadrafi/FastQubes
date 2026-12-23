# The landing page

`public/` is the whole site: plain files, no build step, no server code. `public/_headers` holds the
security headers Cloudflare sends with them.

Try it: `npx wrangler@4 dev` in this folder (or any static server on `public/`, without the headers).

Put it online: `npx wrangler@4 login` once, then `npx wrangler@4 deploy`. Cloudflare makes the DNS
record and the certificate of `cube.amadrafi.dev` (`wrangler.jsonc`) by itself.

- `demo.mp4`: H.264 without sound, 1600 px wide, 1.6 MB; `demo.jpg` is its still, also used when the
  link is shared.
