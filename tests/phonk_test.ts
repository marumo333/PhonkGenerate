import { prepare, SAMPLE_RATE, toWav } from "../src/audio.ts";
import { check } from "../src/check.ts";
import { compile, stepSeconds } from "../src/compile.ts";
import { jsonSchema, type Song } from "../src/schema.ts";
import { decodeWav, encodeWav } from "../vendor/smallbang/packages/smallbang/src/index.ts";

const example = JSON.parse(Deno.readTextFileSync("songs/midnight-run.json"));
const LENGTHS = { tomaranai: 0.93, yoru: 0.85, run: 0.74, midnight: 0.51 };

function assert(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error(message);
}
// deno-lint-ignore no-explicit-any
function edited(change: (s: any) => void) {
  const s = structuredClone(example);
  change(s);
  return check(s);
}
function rejects(path: string, change: Parameters<typeof edited>[0]) {
  const { song, issues } = edited(change);
  assert(song === null, `${path}: 通ってしまった`);
  assert(
    issues.some((i) => i.level === "error" && i.path.startsWith(path)),
    `${path}: 場所が違う ${JSON.stringify(issues)}`,
  );
}
function tone(seconds: number, gain = 0.5) {
  return Float32Array.from(
    { length: seconds * SAMPLE_RATE },
    (_, i) => gain * Math.sin(i * 2 * Math.PI * 300 / SAMPLE_RATE),
  );
}
const wavOf = (x: Float32Array) => new Uint8Array(encodeWav(x, SAMPLE_RATE));
const rms = (x: Float32Array) => Math.sqrt(x.reduce((a, v) => a + v * v, 0) / x.length);

Deno.test("例の曲は注意なしで通る", () => {
  const { song, issues } = check(example);
  assert(song && issues.length === 0, JSON.stringify(issues));
});

Deno.test("smallBANG が見逃した間違いを止める", () => {
  rejects("bpm", (s) => s.bpm = 999);
  rejects("sections.1", (s) => s.sections[1].cowbel = ["call"]);
  rejects("sections.1.cowbell.0", (s) => s.sections[1].cowbell[0] = "cal");
  rejects("sections.1.shouts.0.voice", (s) => s.sections[1].shouts[0].voice = "tomarana");
  rejects("arrange.1", (s) => s.arrange[1] = "dorp");
});

Deno.test("組み込みの名前を riff や声として通さない", () => {
  rejects("sections.1.cowbell.0", (s) => s.sections[1].cowbell[0] = "constructor");
  rejects("sections.1.shouts.0.voice", (s) => s.sections[1].shouts[0].voice = "constructor");
});

Deno.test("拍数と音名の間違いを止める", () => {
  rejects("riffs.call", (s) => s.riffs.call = "G5 . . .");
  rejects("riffs.call[1]", (s) => s.riffs.call = s.riffs.call.replace("G5", "H5"));
  rejects("sections.1.shouts.0.bar", (s) => s.sections[1].shouts[0].bar = 9);
  rejects("sections.1.bass.roots.0", (s) => s.sections[1].bass.roots[0] = "G5");
  rejects("sections.0.pad.0", (s) => s.sections[0].pad[0] = "G8");
});

Deno.test("声の言語・性別・読みがなの間違いを止める", () => {
  rejects("voices.tomaranai.reading", (s) => delete s.voices.tomaranai.reading);
  rejects("voices.tomaranai.reading", (s) => s.voices.tomaranai.reading = "もう止まらない");
  rejects("voices.run.text", (s) => s.voices.run.text = "Run 走れ");
  rejects("voices.run.text", (s) => s.voices.run.text = "[[rate 9]] run");
  rejects("voices.run.gender", (s) => s.voices.run.gender = "robot");
  rejects("voices.run.language", (s) => s.voices.run.language = "french");
  rejects("voices.run.volume", (s) => s.voices.run.volume = 2);
});

Deno.test("調から外れた音は注意にとどめる", () => {
  const { song, issues } = edited((s) => s.riffs.call = s.riffs.call.replace("G5", "G#5"));
  assert(song && issues.length === 1 && issues[0].level === "warning", JSON.stringify(issues));
});

Deno.test("声が小節からはみ出すか重なると止まる", () => {
  const song = edited((s) => s.sections[1].shouts[0].every = 2).song as Song;
  const at = (lengths: Record<string, number>) => compile(song, lengths).issues.map((i) => i.message);
  assert(at(LENGTHS).length === 0, "例の曲が引っかかった");
  assert(at({ ...LENGTHS, midnight: 3 }).some((m) => m.includes("はみ出す")), "はみ出しを見逃した");
  assert(at({ ...LENGTHS, tomaranai: 3 }).some((m) => m.includes("重なる")), "重なりを見逃した");
});

Deno.test("every と fillEvery は決まった回数だけ展開される", () => {
  const { track } = compile(check(example).song as Song, LENGTHS);
  const drop = track.split("[drop x8]")[1].split("[break")[0];
  const row = (name: string) => drop.split("\n").find((l) => l.startsWith(name + " "))!.split(" ").slice(1);
  const hits = row("v_tomaranai").map((t, i) => t === "A3" ? i : -1).filter((i) => i >= 0);
  assert(hits.join() === "0,1,2,3,64,65,66,67", hits.join());
  const kick = row("kick"), bar = (n: number) => kick.slice(n * 16, n * 16 + 16).join("");
  assert(kick.length === 128 && bar(3) === bar(7) && bar(3) !== bar(0) && bar(0) === bar(4), "フィルの位置が違う");
});

Deno.test("声は指定した拍で鳴り、音量指定が効く", async () => {
  const base = {
    title: "t",
    bpm: 120,
    key: "G minor",
    seed: 1,
    riffs: {},
    arrange: ["a"],
    voices: {
      v: { language: "english", text: "hey", gender: "male", pitch: "low", effort: "soft", volume: 1, drive: 0 },
    },
    sections: [{ name: "a", bars: 2, shouts: [{ voice: "v", bar: 2, step: 5 }] }],
  };
  const render = async (volume: number) => {
    const s = structuredClone(base);
    s.voices.v.volume = volume;
    const { song, issues } = check(s);
    assert(song, JSON.stringify(issues));
    const { samples } = prepare(wavOf(tone(0.4)), 0, volume);
    const { track } = compile(song, { v: samples.length / SAMPLE_RATE });
    return decodeWav(await toWav(track, { v: samples })).samples;
  };
  const full = await render(1), quiet = await render(0.25);
  const onset = full.findIndex((x) => Math.abs(x) > 0.02) / SAMPLE_RATE;
  assert(Math.abs(onset - 20 * stepSeconds(120)) < 0.02, `鳴り始め ${onset}`);
  const ratio = rms(quiet) / rms(full);
  assert(ratio > 0.15 && ratio < 0.45, `音量比 ${ratio}`);
});

Deno.test("録音の前後の無音を切り、無音の録音は断る", () => {
  const padded = new Float32Array(SAMPLE_RATE * 2);
  padded.set(tone(0.5), SAMPLE_RATE);
  const { samples } = prepare(wavOf(padded), 0, 1);
  assert(Math.abs(samples.length / SAMPLE_RATE - 0.5) < 0.01, `長さ ${samples.length / SAMPLE_RATE}`);
  let refused = false;
  try {
    prepare(wavOf(new Float32Array(1000)), 0, 1);
  } catch {
    refused = true;
  }
  assert(refused, "無音を受け入れた");
});

Deno.test("同じ楽譜と声からは同じ WAV ができる", async () => {
  const song = check(example).song as Song;
  const voices = Object.fromEntries(Object.entries(LENGTHS).map(([k, s]) => [k, tone(s)]));
  const once = () => toWav(compile(song, LENGTHS).track, voices);
  const [a, b] = await Promise.all([once(), once()]);
  assert(a.length > SAMPLE_RATE * 60 && a.every((x, i) => x === b[i]), "結果が違う");
});

Deno.test("LLM 用スキーマは知らない項目を許さない", () => {
  const s = jsonSchema();
  assert(s.additionalProperties === false && s.required?.includes("sections"), "スキーマが緩い");
});
