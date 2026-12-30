const paths = {
  new: "M13 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-8M17 3l4 4-10 10-5 1 1-5z",
  books: "M3 4v16M7 7v13M11 4v16M15 5l6 14",
  folder: "M2 8V6q0-2 2-2h5l3 3h8q2 0 2 2v9q0 2-2 2H4q-2 0-2-2V8zm0 2h20",
  pin: "M8 3h8l-1 6 4 4v2H5v-2l4-4zM12 15v6",
  chat: "M6 20l-3 1 1-5a9 9 0 1 1 4 4z",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0zm-2 5 6 6",
  book: "M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14",
  pen: "m4 16 13-13 4 4-13 13-5 1zM14 6l4 4M12 21h10",
  panel: "M3 3h18v18H3zM14 3v18",
  add: "M5 12h14M12 5v14",
  close: "m6 6 12 12M6 18 18 6",
  collapse: "m11 6-6 6 6 6m8-12-6 6 6 6",
  expand: "m5 6 6 6-6 6m8-12 6 6-6 6",
  globe: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM3 12h18M12 3q-8 9 0 18 8-9 0-18",
  settings: "m9.5 3-.6 2.1-1.6.9-2.1-.5-2 3.4 1.5 1.6v2.1l-1.5 1.6 2 3.5 2.1-.5 1.6.9.6 2.1h4.1l.6-2.1 1.7-.9 2.1.5 2-3.5-1.5-1.6v-2.1l1.5-1.6-2-3.4-2.1.5-1.7-.9-.6-2.1zM15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0Z"
};

export function Icon({ name }: { name: keyof typeof paths }) {
  return <svg className="workspace-icon" viewBox="0 0 24 24" aria-hidden="true">
    <path d={paths[name]} />
  </svg>;
}
