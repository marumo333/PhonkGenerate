// 声の録音を用意する。人が置いた録音を優先し、なければ Mac 内蔵の声で作って保存する。
import type { Voice } from "./schema.ts";

const SPEAKER = { male: "Reed", female: "Sandy" };
const LOCALE = { japanese: "ja_JP", english: "en_US" };
const BASE_NOTE = { male: { low: 43, high: 50 }, female: { low: 53, high: 60 } }; // MIDI 番号

export async function recording(name: string, voice: Voice, dir: string): Promise<{ path: string; wav: Uint8Array }> {
  const own = `${dir}/${name}.wav`;
  const made = `${dir}/${name}.${await fingerprint(voice)}.wav`;
  for (const path of [own, made]) {
    const wav = await Deno.readFile(path).catch((e) => {
      if (e instanceof Deno.errors.NotFound) return null;
      throw e;
    });
    if (wav) return { path, wav };
  }
  await Deno.mkdir(dir, { recursive: true });
  await say(voice, made);
  return { path: made, wav: await Deno.readFile(made) };
}

/** 声を決める項目だけの指紋。音量や歪みは後から掛けるので含めない。 */
async function fingerprint(v: Voice): Promise<string> {
  const spoken = v.language === "japanese" ? v.reading : v.text;
  const data = new TextEncoder().encode(JSON.stringify([v.language, spoken, v.gender, v.pitch, v.effort]));
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))].slice(0, 6).map((b) =>
    b.toString(16).padStart(2, "0")
  ).join("");
}

async function run(args: string[]): Promise<string> {
  const r = await new Deno.Command("say", { args }).output();
  if (!r.success) throw new Error(`say が失敗: ${new TextDecoder().decode(r.stderr)}`);
  return new TextDecoder().decode(r.stdout);
}

async function say(v: Voice, path: string) {
  const speaker = (await run(["-v", "?"])).split("\n")
    .map((line) => line.match(/^(.+?)\s+(\w\w_\w\w)\s+#/))
    .find((m) => m?.[1].startsWith(SPEAKER[v.gender]) && m[2] === LOCALE[v.language])?.[1];
  if (!speaker) throw new Error(`${v.language} の ${v.gender} の声が Mac に入っていない`);
  const spoken = v.language === "japanese" ? v.reading : v.text;
  await run([
    "-v",
    speaker,
    "-o",
    path,
    "--data-format=LEI16@44100",
    `[[pbas ${BASE_NOTE[v.gender][v.pitch]}]] ${spoken}`,
  ]);
}
