# The landing page

`public/` is the whole site: plain files, no build step, no server code. `public/_headers` holds the
security headers Cloudflare sends with them.

Try it: `npx wrangler@4 dev` in this folder (or any static server on `public/`, without the headers).

Put it online: `npx wrangler@4 login` once, then `npx wrangler@4 deploy`. Cloudflare makes the DNS
record and the certificate of `cube.amadrafi.dev` (`wrangler.jsonc`) by itself.

- `demo.mp4`: H.264 without sound, 1600 px wide, 1.6 MB; `demo.jpg` is its still, also used when the
  link is shared.
- The download is `FastQubes.tar.xz` of the latest GitHub release, so a new version needs no change
  here. macOS blocks it until its "from the internet" mark is taken off (`xattr -cr`), as the app is
  not notarized; Homebrew does that by itself. With a notarized app that step and the note under it
  can go.
- `heal.js`: the reconstruction section ("healing" in the app and the code; the page says reconstruction,
  the word cubers know), a real solve (19 December 2026). Its moves are also in `index.html`,
  already healed, for visitors without scripts or with motion turned off: change both together.
