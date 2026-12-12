# The behapy logo

The logo is "happy raster", in navy. Its hex face has two eyes made of raster ticks (events across trials) and a smile that is the averaged trace, with a transient curling each corner up. The wordmark is Fraunces SemiBold, converted to outlines, so no font needs to be installed.

## Which file to use

| Use | File |
| --- | --- |
| Logo on light backgrounds | `docs/logo/svg/behapy-logo.svg`, or `docs/logo/png/behapy-logo-h256.png` |
| Logo on dark backgrounds | `docs/logo/svg/behapy-logo-dark.svg`, or `docs/logo/png/behapy-logo-dark-h256.png` |
| Stacked logo (icon above name), for centred layouts and docs sidebars | `docs/logo/svg/behapy-logo-stacked.svg` and `docs/logo/svg/behapy-logo-stacked-dark.svg`, or `docs/logo/png/behapy-logo-stacked-w512.png` and `docs/logo/png/behapy-logo-stacked-dark-w512.png` |
| Icon alone (avatar, docs logo, sticker) | `docs/logo/svg/behapy-icon.svg`, or `docs/logo/png/behapy-icon-256.png`, `-512.png` and `-1024.png` |
| Name alone | `docs/logo/svg/behapy-wordmark.svg` and `docs/logo/svg/behapy-wordmark-dark.svg` |
| Website favicon | `docs/logo/icons/favicon.ico` (16, 32 and 48 px), with `docs/logo/svg/behapy-icon.svg` as the SVG favicon and `docs/logo/icons/apple-touch-icon.png` (180 px) |
| Desktop app icon on Windows | `docs/logo/icons/behapy.ico` (16 to 256 px) |
| Desktop app icon on macOS | `docs/logo/icons/behapy.icns` |
| GitHub social preview (Settings › Social preview) | `docs/logo/png/behapy-social-preview-1280x640.png`, from `docs/logo/svg/behapy-social-preview.svg` |

All PNGs have transparent backgrounds except the social preview. Every icon size is rendered from the vector, not scaled down from a larger PNG.

The desktop app's copies are in `src/behapy/desktop/resources/`: the icon as PNGs of 16, 24, 32, 48, 64, 128, 256 and 512 px, which make its window and taskbar icon, and `behapy.ico`.

## README header that follows GitHub's light or dark theme

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/svg/behapy-logo-dark.svg">
  <img alt="behapy" src="docs/logo/svg/behapy-logo.svg" height="72">
</picture>
```

The README of the repository uses the same element with the PNGs of `docs/logo/png/` at absolute URLs, so that the logo shows on PyPI too.

## Colours

Navy `#0f1b2e` (hex face), green `#1fcf8f` (rim, smile, error band), light ticks `#f1f5f9`, stray ticks `#94a3b8` at 45% opacity, ink `#0f172a` (wordmark on light), white (wordmark on dark).

## Where the files come from

The SVGs are the masters; the PNGs and the icon files were rendered from them.
