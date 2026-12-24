// 楽譜の検査。形は schema.ts、曲としてのつじつまはここで見る。声の長さは録音ができてから compile.ts で見る。
import { type Section, Song, type Voice } from "./schema.ts";

export interface Issue {
  level: "error" | "warning";
  path: string;
  message: string;
}
export type Checked = { song: Song | null; issues: Issue[] };

const PITCH = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

export function midi(note: string): number {
  return PITCH.indexOf(note.slice(0, -1)) + 12 * (Number(note.at(-1)) + 1);
}
export function noteName(n: number): string {
  return PITCH[n % 12] + (Math.floor(n / 12) - 1);
}
/** 根音から数えた半音。0 が主音。 */
export function degree(note: string, key: string): number {
  return (midi(note) - PITCH.indexOf(key.split(" ")[0]) + 120) % 12;
}
export const NATURAL_MINOR = [0, 2, 3, 5, 7, 8, 10];
const COWBELL_SCALE = [...NATURAL_MINOR, 11]; // 導音は暗い緊張感を出す定番なので許す
const RIFF_TOKEN = /^([A-G]#?[0-8]|\.|_)$/;

export function check(input: unknown): Checked {
  const parsed = Song.safeParse(input);
  if (!parsed.success) {
    return {
      song: null,
      issues: parsed.error.issues.map((i) => ({ level: "error", path: i.path.join("."), message: i.message })),
    };
  }
  const song = parsed.data;
  const issues: Issue[] = [];
  const error = (path: string, message: string) => issues.push({ level: "error", path, message });
  const warn = (path: string, message: string) => issues.push({ level: "warning", path, message });

  for (const [name, riff] of Object.entries(song.riffs)) {
    riff.split(" ").forEach((t, i) => {
      const path = `riffs.${name}[${i + 1}]`;
      if (!RIFF_TOKEN.test(t)) error(path, `「${t}」は音名でも . でも _ でもない`);
      else if (t.length > 1 && !COWBELL_SCALE.includes(degree(t, song.key))) {
        warn(path, `${t} は ${song.key} から外れている`);
      }
    });
  }

  const names = song.sections.map((s) => s.name);
  names.forEach((n, i) => {
    if (names.indexOf(n) !== i) error(`sections.${i}.name`, `「${n}」が 2 回ある`);
    if (!song.arrange.includes(n)) warn(`sections.${i}.name`, `「${n}」は arrange にないので鳴らない`);
  });
  song.arrange.forEach((n, i) => {
    if (!names.includes(n)) error(`arrange.${i}`, `「${n}」というセクションはない`);
  });

  song.sections.forEach((s, i) => checkSection(s, `sections.${i}`));

  for (const name of Object.keys(song.voices)) {
    if (!song.sections.some((s) => s.shouts?.some((x) => x.voice === name))) {
      warn(`voices.${name}`, "どこでも使われていない");
    }
  }

  function checkSection(s: Section, at: string) {
    if (!s.drums && !s.bass && !s.cowbell && !s.pad && !s.shouts?.length) error(at, "鳴る音が 1 つもない");
    if (s.fillEvery && !s.drums) error(`${at}.fillEvery`, "drums がないのでフィルを入れられない");
    s.cowbell?.forEach((r, j) => {
      if (!Object.hasOwn(song.riffs, r)) error(`${at}.cowbell.${j}`, `「${r}」という riff はない`);
    });
    s.bass?.roots.forEach((n, j) => {
      if (!NATURAL_MINOR.includes(degree(n, song.key))) {
        warn(`${at}.bass.roots.${j}`, `${n} は ${song.key} から外れている`);
      }
      if (midi(n) < 24 || midi(n) > 47) error(`${at}.bass.roots.${j}`, `${n} はベースの範囲（C1〜B2）の外`);
    });
    s.pad?.forEach((n, j) => {
      if (!NATURAL_MINOR.includes(degree(n, song.key))) {
        error(`${at}.pad.${j}`, `${n} は ${song.key} にないので和音を決められない`);
      }
      if (midi(n) < 36 || midi(n) > 71) error(`${at}.pad.${j}`, `${n} は和音の範囲（C2〜B4）の外`);
    });
    s.shouts?.forEach((x, j) => {
      if (!Object.hasOwn(song.voices, x.voice)) error(`${at}.shouts.${j}.voice`, `「${x.voice}」という声はない`);
      if (x.bar > s.bars) error(`${at}.shouts.${j}.bar`, `${s.bars} 小節しかないのに ${x.bar} 小節目を指定している`);
    });
  }
  return { song: issues.some((i) => i.level === "error") ? null : song, issues };
}

/** 声の種類ごとに、使う合成器で指定どおりにできないことを返す。 */
export function voiceLimits(voices: Record<string, Voice>): Issue[] {
  return Object.entries(voices).filter(([, v]) => v.effort === "shout").map(([name]) => ({
    level: "warning",
    path: `voices.${name}.effort`,
    message: "Mac 内蔵の声は叫べない。drive で歪ませるか、out/voices に録音を置く",
  }));
}
