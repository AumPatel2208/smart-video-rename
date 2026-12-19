export type Meta = {
  filename: string;
  description: string;
  tags: string[];
  scene?: string;
  shot?: string;
  take?: string;
};
export type Clip = {
  name: string;
  path: string;
  size: number;
  duration: number;
  image?: string;
  audio: boolean;
  stamp: string;
  meta?: Meta;
  tokens?: number;
  error?: string;
  selected: boolean;
  sample?: number;
};
export type RecordInfo = {
  path: string;
  date: string;
  mode: string;
  folder: string;
  count: number;
  total: number;
};
export type Preview = {
  mode: string;
  rows: {
    source: string;
    target: string;
    issue: string;
    metadata: Record<string, string>;
  }[];
};
export type Summary = {
  remaining: string[];
  count: number;
  total: number;
  folder: string;
  log: string;
  warnings: string[];
};
export const modes = {
  copy: ["Save copies", "Keep the originals untouched."],
  rename: ["Rename in place", "Changes your original files."],
  link: ["Create symbolic links", "Advanced · Links need the originals."],
  move: [
    "Move and rename",
    "Advanced · Removes files from their original folder.",
  ],
};
export type Mode = keyof typeof modes;
export const samples: Clip[] = ["Coastline", "Surf_session", "Lighthouse"].map(
  (name, i) => ({
    name: "IMG_" + (4821 + i) + ".MOV",
    path: String(i),
    size: 0,
    duration: [18, 27, 14][i],
    stamp: "",
    audio: true,
    selected: true,
    sample: i,
    meta: {
      filename: "Cornwall_" + name,
      description: [
        "Sunlit cliffs along the Cornish coast",
        "A surfer riding a wave",
        "A white lighthouse above the sea",
      ][i],
      tags: ["Cornwall", "coast", name.split("_")[0]],
    },
  }),
);
export const links = {
  studio: "https://aistudio.google.com/apikey",
  pricing: "https://ai.google.dev/gemini-api/docs/pricing",
  billing: "https://aistudio.google.com/billing",
  keys: "https://ai.google.dev/gemini-api/docs/api-key",
  terms: "https://ai.google.dev/gemini-api/terms",
  quota: "https://ai.google.dev/gemini-api/docs/rate-limits",
};
export const defaults = {
  model: "gemini-2.5-flash",
  extensions: "mp4, mov, avi, mkv, webm, m4v",
  slate: false,
  parallel: false,
  workers: 4,
  proxy: 20,
  simple: false,
  secondary: false,
};
export const leaf = (path: string) => path.split(/[\\/]/).pop();
export function estimate(model: string, clips: Clip[]) {
  if (model !== "gemini-2.5-flash-lite")
    return "Cost unknown for this model. Check current pricing before continuing.";
  const seconds = clips.reduce((s, c) => s + c.duration, 0);
  const audio = clips.reduce((s, c) => s + (c.audio ? c.duration : 0), 0);
  const price = (fps: number, out: number) =>
    "$" +
    (
      (seconds * fps * 0.1 +
        audio * 32 * 0.3 +
        clips.length * (600 * 0.1 + out * 0.4)) /
      1e6
    ).toFixed(4);
  return (
    "Illustrative paid estimate " +
    price(66, 100) +
    " – " +
    price(258, 1000) +
    " USD. Assumes 600 prompt and 100–1,000 output tokens per clip. Thinking, retries and rate changes can increase costs."
  );
}
export function nameIssues(clips: Clip[]) {
  const issues = new Map<string, string>();
  const used = new Set<string>();
  for (const clip of clips) {
    const stem = clip.meta?.filename || "";
    const name = (stem + clip.name.slice(clip.name.lastIndexOf(".")))
      .normalize()
      .toLowerCase();
    if (
      !stem.trim() ||
      /[<>:"/\\|?*\x00-\x1f]|[ .]$/.test(stem) ||
      /^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(stem) ||
      new TextEncoder().encode(stem).length >= 245
    )
      issues.set(clip.path, "Choose a shorter, valid filename.");
    else if (used.has(name))
      issues.set(clip.path, "Another clip has this name.");
    used.add(name);
  }
  return issues;
}

export type LocalSnapshot = {
  id: string;
  title: string;
  repository: string;
  revision: string;
  location: string;
  installed: boolean;
  damaged: boolean;
  active: boolean;
  loaded: boolean;
  available: boolean;
  stage: string;
  downloaded: number;
  downloadBytes: number;
  free: number;
};
