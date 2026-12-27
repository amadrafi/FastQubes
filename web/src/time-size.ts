// How large the time is written, for the window's size. In pixels from here and not in vw or vh in
// app.css: shown larger (native/app/src/zoom.rs), WebKit takes a font size in those units from the
// window as it is without the zoom, and the time would lie over what is around it.

/** `width` and `height`: of the window, in the page's pixels. */
export function timeSize(width: number, height: number): number {
  const [least, most, wide, high] = width <= 640 ? [48, 110, 0.17, 0.24] : [76, 230, 0.126, 0.21]; // as app.css's small windows
  return Math.round(Math.max(least, Math.min(most, wide * width, high * height)));
}

export function watchTimeSize() {
  const fit = () => document.documentElement.style.setProperty('--time', `${timeSize(innerWidth, innerHeight)}px`);
  addEventListener('resize', fit);
  fit();
}
