import { prepare, SAMPLE_RATE, toWav } from "./audio.ts";
import { check, type Issue, voiceLimits } from "./check.ts";
import { compile } from "./compile.ts";
import { jsonSchema } from "./schema.ts";
import { recording } from "./voice.ts";

const USAGE = `使い方:
  deno task phonk schema                       LLM に渡す JSON Schema を表示
  deno task phonk check  <曲.json>             楽譜だけを検査
  deno task phonk render <曲.json> <out/曲.wav>  声を用意して WAV と .track を書き出す`;

function show(issues: Issue[]) {
  for (const i of issues) {
    console.error(`${i.level === "error" ? "誤り" : "注意"}  ${i.path || "(全体)"}: ${i.message}`);
  }
  if (issues.some((i) => i.level === "error")) Deno.exit(1);
}

function read(path: string) {
  let data: unknown;
  try {
    data = JSON.parse(Deno.readTextFileSync(path));
  } catch (e) {
    console.error(`誤り  ${path}: ${e instanceof Error ? e.message : e}`);
    Deno.exit(1);
  }
  const { song, issues } = check(data);
  show(issues);
  return song!;
}

const [command, input, output] = Deno.args;
if (command === "schema") {
  console.log(JSON.stringify(jsonSchema(), null, 2));
} else if (command === "check" && input) {
  read(input);
  console.log("楽譜に誤りはありません（声の長さは render で確認します）");
} else if (command === "render" && input && output?.endsWith(".wav")) {
  const song = read(input);
  const samples: Record<string, Float32Array> = {};
  const seconds: Record<string, number> = {};
  const made: typeof song.voices = {};
  for (const [name, voice] of Object.entries(song.voices)) {
    const { path, wav } = await recording(name, voice, "out/voices");
    const ready = prepare(wav, voice.drive, voice.volume);
    if (ready.clipped > 0.001) {
      show([{ level: "warning", path: `voices.${name}`, message: `${path} は録音の時点で音割れしている` }]);
    }
    if (!path.endsWith(`/${name}.wav`)) made[name] = voice;
    samples[name] = ready.samples;
    seconds[name] = ready.samples.length / SAMPLE_RATE;
    console.log(`声  ${name}  ${seconds[name].toFixed(2)} 秒  ${path}`);
  }
  show(voiceLimits(made));
  const { track, issues } = compile(song, seconds);
  show(issues);
  Deno.writeTextFileSync(output.replace(/\.wav$/, ".track"), track);
  Deno.writeFileSync(output, await toWav(track, samples));
  console.log(`曲  ${output}`);
} else {
  console.error(USAGE);
  Deno.exit(2);
}
