export type ThemePreference = "light" | "dark" | "auto";
export type AccentPreference = "cinnabar" | "indigo" | "teal" | "amber" | "violet";

const THEME_KEY = "paperread.theme";
const ACCENT_KEY = "paperread.accent";

export function loadThemePreference(): ThemePreference {
  try {
    const value = localStorage.getItem(THEME_KEY);
    if (value === "light" || value === "dark" || value === "auto") return value;
  } catch {
    // Storage can be unavailable; fall through to the default.
  }
  return "auto";
}

export function loadAccentPreference(): AccentPreference {
  try {
    const value = localStorage.getItem(ACCENT_KEY);
    if (value === "cinnabar" || value === "indigo" || value === "teal" || value === "violet" || value === "amber") {
      return value;
    }
  } catch {
    // Storage can be unavailable; fall through to the default.
  }
  return "cinnabar";
}

export function prefersDarkTheme(): boolean {
  return globalThis.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
}

export function applyThemePreference(preference: ThemePreference): "light" | "dark" {
  const resolved = preference === "auto" ? (prefersDarkTheme() ? "dark" : "light") : preference;
  document.documentElement.dataset.theme = resolved;
  return resolved;
}

export function applyAccentPreference(preference: AccentPreference): void {
  document.documentElement.dataset.accent = preference;
}

export function saveThemePreference(preference: ThemePreference): "light" | "dark" {
  try {
    localStorage.setItem(THEME_KEY, preference);
  } catch {
    // Ignore persistence failures; the theme still applies for this session.
  }
  return applyThemePreference(preference);
}

export function saveAccentPreference(preference: AccentPreference): void {
  try {
    localStorage.setItem(ACCENT_KEY, preference);
  } catch {
    // Ignore persistence failures; the accent still applies for this session.
  }
  applyAccentPreference(preference);
}
