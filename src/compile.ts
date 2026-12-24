// 検査済みの楽譜を smallBANG の .track に変換する。同じ入力からは必ず同じ文字列になる。
import { degree, type Issue, midi, noteName } from "./check.ts";
import type { Section, Song } from "./schema.ts";

const STEPS = 16;
const REST = ".";

const DRUMS: Record<NonNullable<Section["drums"]>, Record<"kick" | "clap" | "hat", string>> = {
  drift: { kick: "X..x..X...X..x..", clap: "....X.......X...", hat: "X.o.x.oxX.o.x.x." },
  drive: { kick: "X..x..X.X.X..x..", clap: "....X.......X..x", hat: "XoxoXoxoXoxoXoxo" },
  half: { kick: "X.....x...x.....", clap: "........X.......", hat: "x.x.x.x.x.x.x.xx" },
  hats: { kick: "................", clap: "................", hat: "x.x.x.x.x.x.x.xx" },
};
const FILL = { kick: "X..x..X.X.x.xxXx", clap: "....X...x.x.XXXX", hat: "X.o.x.oxX.xxxxxx" };
// r は根音、R は 1 オクターブ上
const BASS: Record<NonNullable<Section["bass"]>["pattern"], string> = {
  bounce: "r__r_.r__.R_.r_.",
  drive: "r__r_.r_r.R_.rR_",
  long: "r_____________..",
};

const HEADER = `beats 4
steps 16
swing 0.08
humanize 0.2
master 1.6

inst boom = sample 808kick
inst clap = sample 808clap reverb 0.12
inst hat = sample 808hat pan 0.15
inst bass = sine drive 0.9 cutoff 1400 attack 0.003 decay 0.3 sustain 0.9 release 0.06 glide 0.06 duck 0.55
inst grit = saw drive 1 cutoff 2600 resonance 2 hpf 120 crush 8 attack 0.003 decay 0.25 sustain 0.5 release 0.05 glide 0.06 octave 1 duck 0.6
inst cow = square bp 1500 resonance 0.9 drive 0.55 crush 9 attack 0.001 decay 0.16 sustain 0 release 0.05 reverb 0.16 delay 0.1
inst pad = saw unison 5 detune 22 cutoff 620 attack 0.25 decay 0.3 sustain 0.8 release 0.5 reverb 0.45 duck 0.7

fx delay sync 3 feedback 0.3 wet 0.3
fx reverb room 0.86 damp 0.5 wet 0.35
fx master compress 0.45
`;

export const stepSeconds = (bpm: number) => 60 / bpm / 4;
export const voiceRow = (name: string) => `v_${name}`;

/** seconds は声ごとの録音の長さ。声が小節や次の声にぶつかるときは issues に入れる。 */
export function compile(song: Song, seconds: Record<string, number>): { track: string; issues: Issue[] } {
  const issues: Issue[] = [];
  const voices = Object.keys(song.voices);
  const blocks = song.sections.map((s, i) => {
    const rows: [string, string[]][] = [];
    const cycle = <T>(list: T[], make: (x: T) => string[]) =>
      Array.from({ length: s.bars }, (_, b) => make(list[b % list.length])).flat();

    if (s.drums) {
      const beat = DRUMS[s.drums];
      const part = (p: keyof typeof FILL) =>
        Array.from({ length: s.bars }, (_, b) => [...(s.fillEvery && (b + 1) % s.fillEvery === 0 ? FILL : beat)[p]])
          .flat();
      rows.push(["kick", part("kick")], ["boom", part("kick")], ["clap", part("clap")], ["hat", part("hat")]);
    }
    if (s.bass) {
      const { pattern, roots } = s.bass;
      const line = cycle(
        roots,
        (root) => [...BASS[pattern]].map((c) => c === "r" ? root : c === "R" ? noteName(midi(root) + 12) : c),
      );
      rows.push(["bass", line], ["grit", line]);
    }
    if (s.cowbell) {
      // 5 度を重ねて、金属の濁りをまねる
      rows.push([
        "cow",
        cycle(
          s.cowbell,
          (r) => song.riffs[r].split(" ").map((t) => t.length > 1 ? `${t}+${noteName(midi(t) + 7)}` : t),
        ),
      ]);
    }
    if (s.pad) {
      rows.push(["pad", cycle(s.pad, (root) => [triad(root, song.key), ...Array(STEPS - 1).fill("_")])]);
    }
    for (const v of voices) {
      const row = shoutRow(s, v, `sections.${i}`);
      if (row) rows.push([voiceRow(v), row]);
    }
    return `[${s.name} x${s.bars}]\n${rows.map(([n, steps]) => `${n} ${steps.join(" ")}`).join("\n")}\n`;
  });

  function shoutRow(s: Section, voice: string, at: string): string[] | null {
    const mine = (s.shouts ?? []).map((x, j) => ({ ...x, j })).filter((x) => x.voice === voice);
    if (!mine.length) return null;
    const row = Array<string>(s.bars * STEPS).fill(REST);
    for (const x of mine) {
      const shift = x.shift ?? 0, stutter = x.stutter ?? 0;
      const note = noteName(60 + shift);
      const body = Math.ceil(seconds[voice] / 2 ** (shift / 12) / stepSeconds(song.bpm));
      for (let bar = x.bar; bar <= s.bars; bar += x.every ?? Infinity) {
        const start = (bar - 1) * STEPS + x.step - 1;
        const tokens = [...Array(stutter).fill(note), note, ...Array(Math.max(0, body - 1)).fill("_")];
        const where = `${at}.shouts.${x.j}`;
        if (start + tokens.length > row.length) {
          issues.push({
            level: "error",
            path: where,
            message: `${bar} 小節目からの「${voice}」がセクションの終わりを ${
              start + tokens.length - row.length
            } ステップはみ出す`,
          });
        } else if (row.slice(start, start + tokens.length).some((t) => t !== REST)) {
          issues.push({
            level: "error",
            path: where,
            message: `${bar} 小節目からの「${voice}」が、前の「${voice}」と重なる`,
          });
        } else row.splice(start, tokens.length, ...tokens);
      }
    }
    return row;
  }

  const used = voices.filter((v) => song.sections.some((s) => s.shouts?.some((x) => x.voice === v)));
  const insts = used.map((v) => `inst ${voiceRow(v)} = sample "${v}" reverb 0.18 delay 0.12`).join("\n");
  const gain = (name: string, v: number) => `auto ${name} gain\n  0  ${v}\n`;
  const mix = [
    song.sections.some((s) => s.pad) ? gain("pad", 0.2) : "",
    song.sections.some((s) => s.cowbell) ? gain("cow", 1) : "",
    song.sections.some((s) => s.bass) ? gain("grit", 1) : "",
  ].join("");
  const track = `bpm ${song.bpm}\nseed ${song.seed}\n${HEADER}${insts}\n\n${blocks.join("\n")}\narrange ${
    song.arrange.join(" ")
  }\n\n${mix}`;
  return { track, issues };
}

/** 調の中の 3 和音。2 度だけは減 5 度になるので、完全 5 度に直して濁りを避ける。 */
function triad(root: string, key: string): string {
  const third = [0, 2, 5, 7].includes(degree(root, key)) ? 3 : 4;
  return [0, 7, 12 + third].map((n) => noteName(midi(root) + n)).join("+");
}
