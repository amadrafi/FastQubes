# Signing and notarizing the Mac app

A downloaded app opens normally only if it is signed with a Developer ID certificate and notarized:
checked by Apple, which gives it a ticket. The release does both (`sign_app.sh`) as soon as the five
secrets below exist. Without them it makes the unsigned app as before. With only some of them it stops
and says which are missing.

## What you need to do, once

Never put a certificate, key or password in the repository, an issue or a chat: only in the secrets.

1. **Join the [Apple Developer Program](https://developer.apple.com/programs/enroll/)** (99 USD a year).
   It needs an Apple Account with two-factor authentication. As an individual you enroll with your legal
   name, which people can see as the app's developer.
2. **Make the certificate**, on your Mac.
   - In Keychain Access: Certificate Assistant > Request a Certificate From a Certificate Authority,
     saved to disk. This also makes the private key, which stays in your keychain.
   - In [Certificates](https://developer.apple.com/account/resources/certificates/list): +, then
     **Developer ID Application** (not Installer), and "G2 Sub-CA" if it asks. Upload the request,
     download the certificate and double-click it.
   - In Keychain Access, under My Certificates: right-click "Developer ID Application: ...", Export, as
     `.p12`, with a new password. Keep a copy somewhere safe.
3. **Make the notary key**: [App Store Connect](https://appstoreconnect.apple.com/access/integrations/api),
   Users and Access > Integrations > App Store Connect API > **Team Keys** (individual keys do not work
   for this), role Developer. The `.p8` file can be downloaded only once.
4. **Add the secrets** on GitHub: Settings > Environments > `release` (make it if it is not there).
   Under "Deployment branches and tags" allow only `main`, so that no other branch can use them. Then,
   under "Environment secrets":

   | Secret | What goes in |
   |--------|--------------|
   | `APPLE_CERTIFICATE` | the `.p12` as text: `base64 -i certificate.p12 \| pbcopy`, then paste |
   | `APPLE_CERTIFICATE_PASSWORD` | the password you exported it with |
   | `APPLE_NOTARY_KEY` | all of the `.p8` file's text, with its BEGIN and END lines |
   | `APPLE_NOTARY_KEY_ID` | the key's ID, in the list of keys |
   | `APPLE_NOTARY_ISSUER_ID` | the issuer ID, above that list |

5. **Try it** without touching a release: Actions > Release > Run workflow, on `main`, with the version in
   `pyproject.toml` (its release must exist, for the models) and "Only try it" ticked. Download the app
   from the run's page in a browser, put it into Applications and open it: macOS should only ask whether
   to open an app from the internet. Check that the camera works, as no test on GitHub can.

Then release as always (`packaging/homebrew/README.md`).

**Each year:** the certificate is valid for one year. Make a new one (step 2) and replace the first two
secrets. Apps already released go on working: their signature is timestamped.

## After the first notarized release

- `site/public/index.html`: take out the `xattr` command and the note under it, and in `site/README.md`
  the sentences about them; deploy the site. Not before: the site downloads the latest release.
- `README.md` ("The app has no paid Apple certificate") and `packaging/homebrew/README.md`: say that it is
  notarized.
- The cask needs nothing: `make_cask.py --notarized`, which the release passes, leaves out the step that
  takes macOS's mark off.
- macOS asks for the camera once more after the update, as the app is signed by someone else for it.

## How it works

- `sign_app.sh` signs every program and library in the app one by one (Apple advises against
  `codesign --deep`), with the hardened runtime, which notarization requires.
- `app.entitlements` is the one exception from the hardened runtime: the camera, for the app and for the
  engine's Python, which opens it. Libraries need none, as all carry the same signature.
- `sign_app.sh --rehearse` does the same without a certificate, which finds what the hardened runtime
  breaks. The trial above does this when there are no secrets.
- Notarizing usually takes minutes; the first apps of a new account can take much longer. If the release
  gives up waiting, run it again. Apple's log, with what it objects to, is in the run's output.
- By hand, with the certificate in your keychain: `build_app.sh`, then `sign_app.sh` (see its top).

Apple's pages: [notarizing](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution),
[from the command line](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow),
[certificates](https://developer.apple.com/help/account/certificates/create-developer-id-certificates/),
[API keys](https://developer.apple.com/documentation/appstoreconnectapi/creating-api-keys-for-app-store-connect-api).
