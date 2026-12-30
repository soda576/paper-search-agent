import { useEffect, useId, useRef, useState } from "react";

export function ChoiceMenu({ label, value, options, onChange, disabled }: {
  label: string; value: string; options: { value: string; label: string }[];
  onChange: (value: string) => void; disabled?: boolean;
}) {
  const id = useId();
  const root = useRef<HTMLSpanElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const [active, setActive] = useState<number | null>(null);
  const [above, setAbove] = useState(false);
  const selected = options.findIndex((item) => item.value === value);
  function show() {
    const rect = trigger.current?.getBoundingClientRect();
    setAbove(Boolean(rect && innerHeight - rect.bottom < Math.min(250, options.length * 35 + 12) && rect.top > innerHeight / 2));
    setActive(Math.max(0, selected));
  }
  function choose(index: number) {
    if (options[index]) onChange(options[index].value);
    setActive(null);
  }
  const open = active !== null;
  useEffect(() => {
    if (!open) return;
    function outside(event: PointerEvent) {
      if (!root.current?.contains(event.target as Node)) setActive(null);
    }
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [open]);
  useEffect(() => {
    if (active !== null) document.getElementById(id + active)?.scrollIntoView?.({ block: "nearest" });
  }, [active, id]);
  return <span className="choice" ref={root}>
    <button type="button" className="choice-trigger" role="combobox" aria-label={label} disabled={disabled}
      aria-expanded={open} aria-haspopup="listbox" aria-controls={open ? id : undefined}
      aria-activedescendant={active !== null ? id + active : undefined} ref={trigger}
      onBlur={() => setActive(null)} onClick={() => open ? setActive(null) : show()}
      onKeyDown={(e) => {
        if (e.key === "Escape" && open) { e.stopPropagation(); setActive(null); return; }
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          if (active === null) show();
          else setActive(Math.min(options.length - 1, Math.max(0, active + (e.key === "ArrowDown" ? 1 : -1))));
        } else if (active !== null && ["Enter", " ", "Home", "End"].includes(e.key)) {
          e.preventDefault();
          if (e.key === "Home") setActive(0);
          else if (e.key === "End") setActive(options.length - 1);
          else choose(active);
        }
      }}>
      <span>{options[selected]?.label ?? label}</span><span className="choice-arrow" aria-hidden="true" />
    </button>
    {open ? <span className="choice-list" data-above={above} role="listbox" aria-label={label} id={id}>
      {options.map((item, i) => <span role="option" id={id + i} key={item.value} aria-selected={i === selected}
        data-active={i === active} onMouseDown={(e) => e.preventDefault()} onClick={() => choose(i)}>
        <span>{item.label}</span>{i === selected ? <b aria-hidden="true">✓</b> : null}
      </span>)}
    </span> : null}
  </span>;
}
