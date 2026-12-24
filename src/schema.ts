// 曲の型。型・検査・LLM に渡す JSON Schema は、すべてこの 1 か所の定義から作る。
import { z } from "zod";

const Name = z.string().regex(/^[a-z][a-z0-9_]{0,23}$/).describe("小文字の英数字と _");
const Note = z.string().regex(/^[A-G]#?[0-8]$/).describe("音名と高さ。例: G1, D#2");
const Ratio = z.number().min(0).max(1);

export const DRUMS = ["drift", "drive", "half", "hats"] as const;
export const BASSES = ["bounce", "drive", "long"] as const;

const voiceBase = {
  gender: z.enum(["male", "female"]),
  pitch: z.enum(["low", "high"]).describe("声の低さ・高さ"),
  effort: z.enum(["soft", "shout"]).describe("声の張り"),
  volume: Ratio.describe("曲の中での大きさ"),
  drive: Ratio.describe("歪み。0 で加工なし"),
};

const Voice = z.discriminatedUnion("language", [
  z.strictObject({
    language: z.literal("japanese"),
    text: z.string().min(1).max(80),
    reading: z.string().regex(/^[ぁ-ゖァ-ヺー、。 ]+$/).max(120)
      .describe("発音どおりの読みがな。助詞の「は」「へ」は「わ」「え」と書く"),
    ...voiceBase,
  }),
  z.strictObject({
    language: z.literal("english"),
    text: z.string().regex(/^[A-Za-z0-9 ,.!?'-]+$/).max(120),
    ...voiceBase,
  }),
]);

// 繰り返しは「every 小節ごと」だけ。回数が必ず決まるので、終わらない曲は書けない。
const Shout = z.strictObject({
  voice: Name,
  bar: z.int().min(1).max(32).describe("最初に鳴らす小節。1 から数える"),
  step: z.int().min(1).max(16).describe("小節の中の位置。16 分音符で 1 から数える"),
  every: z.int().min(1).max(32).optional().describe("この小節数ごとに繰り返す"),
  stutter: z.int().min(1).max(8).optional().describe("本編の前に頭だけを刻む回数"),
  shift: z.int().min(-12).max(12).optional().describe("半音単位の上げ下げ。下げると長くなる"),
});

const Section = z.strictObject({
  name: Name,
  bars: z.int().min(1).max(32),
  drums: z.enum(DRUMS).optional(),
  fillEvery: z.int().min(2).max(16).optional().describe("この小節数ごとに、最後の小節をフィルにする"),
  bass: z.strictObject({
    pattern: z.enum(BASSES),
    roots: z.array(Note).min(1).max(8).describe("1 小節に 1 音。足りなければ頭に戻る"),
  }).optional(),
  cowbell: z.array(Name).min(1).max(8).optional().describe("riffs の名前。1 小節に 1 つ。足りなければ頭に戻る"),
  pad: z.array(Note).min(1).max(8).optional().describe("和音の根音。1 小節に 1 つ"),
  shouts: z.array(Shout).max(16).optional(),
});

export const Song = z.strictObject({
  title: z.string().min(1).max(80),
  bpm: z.int().min(100).max(180),
  key: z.string().regex(/^[A-G]#? minor$/).describe("例: G minor"),
  seed: z.int().min(0).max(999999),
  riffs: z.record(Name, z.string().regex(/^\S+( \S+){15}$/))
    .describe("カウベル 1 小節。音名か . (休み) か _ (伸ばす) を空白区切りで 16 個"),
  voices: z.record(Name, Voice),
  sections: z.array(Section).min(1).max(12),
  arrange: z.array(Name).min(1).max(32).describe("sections の名前を演奏順に"),
});

export type Song = z.infer<typeof Song>;
export type Voice = z.infer<typeof Voice>;
export type Section = z.infer<typeof Section>;

export const jsonSchema = () => z.toJSONSchema(Song, { io: "input" });
