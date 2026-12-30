export function flyPaperToLibrary(card: HTMLElement) {
  const book = document.querySelector<HTMLElement>("[data-library-destination]");
  if (!card.isConnected || !book || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;

  const from = card.getBoundingClientRect();
  const to = book.getBoundingClientRect();
  if (!from.width || !to.width) return;
  const centerX = from.left + from.width / 2;
  const centerY = from.top + from.height / 2;
  const targetX = to.left + to.width / 2;
  const targetY = to.top + to.height / 2;
  const count = 24;
  const width = from.width / count;
  const columns = getComputedStyle(card).gridTemplateColumns;
  const strips = Array.from({ length: count }, (_, index) => {
    const strip = document.createElement("div");
    const copy = card.cloneNode(true) as HTMLElement;
    copy.querySelectorAll("[id]").forEach((element) => element.removeAttribute("id"));
    copy.querySelector(".folder-picker-panel")?.remove();
    copy.inert = true;
    strip.className = "paper-flight";
    strip.setAttribute("aria-hidden", "true");
    Object.assign(strip.style, {
      left: `${from.left + index * width}px`, top: `${from.top}px`,
      width: `${width + 0.4}px`, height: `${from.height}px`
    });
    Object.assign(copy.style, {
      position: "absolute", left: `${-index * width}px`, top: "0",
      width: `${from.width}px`, height: `${from.height}px`,
      gridTemplateColumns: columns,
    });
    strip.append(copy);
    return strip;
  });
  document.body.append(...strips);
  const started = performance.now();
  function animate(now: number) {
    const t = Math.min(1, (now - started) / 310);
    if (t === 1 || !card.isConnected) {
      strips.forEach((strip) => strip.remove());
      if (card.isConnected) {
        book?.animate([{ backgroundColor: "var(--accent-soft)" }, { backgroundColor: "transparent" }], 240);
      }
      return;
    }
    const travel = Math.pow(t, 1.55);
    const bend = Math.sin(Math.PI * t);
    const scaleX = .016 + .984 * Math.pow(1 - t, 1.04);
    strips.forEach((strip, index) => {
      const band = (index + .5) / count;
      const scaleY = (.10 + .90 * Math.pow(1 - t, .74)) * (1 - .62 * bend * (1 - band));
      const x = (targetX - centerX) * travel + (band - .5) * from.width * (scaleX - 1);
      const y = (targetY - centerY) * travel - 44 * bend + (band - .5) * 42 * bend;
      strip.style.transform = `translate(${x}px, ${y}px) scale(${scaleX}, ${scaleY})`;
      strip.style.opacity = String(t > .85 ? (1 - t) / .15 : 1);
    });
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}
