import {
  errMessage,
  openaiErrorMessage,
  safeStorageGet,
  safeStorageSet,
  swapObjectUrl,
} from "./util";

const MODEL_KEY = "honkbox.voice.model";

function loadModel(): string {
  return safeStorageGet(MODEL_KEY) ?? "";
}

const RATE = 16000;

function encodeWav(samples: Float32Array): Blob {
  const n = samples.length;
  const buf = new ArrayBuffer(44 + n * 2);
  const v = new DataView(buf);
  const ascii = (off: number, s: string): void => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };

  ascii(0, "RIFF");
  v.setUint32(4, 36 + n * 2, true);
  ascii(8, "WAVE");
  ascii(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, RATE, true);
  v.setUint32(28, RATE * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  ascii(36, "data");
  v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const s = Math.max(-1, Math.min(1, samples[i] ?? 0));
    v.setInt16(44 + i * 2, s * 32767, true);
  }

  return new Blob([buf], { type: "audio/wav" });
}

// Non-ok response → the server's OpenAI envelope message when present.
async function responseError(res: Response, what: string): Promise<never> {
  const detail = openaiErrorMessage(await res.json().catch(() => null));
  throw new Error(`${what} ${res.status}${detail ? `: ${detail}` : ""}`);
}

// Records 16kHz mono float chunks via AudioContext; downsamples on the
// fly when the device runs at a higher rate.
async function record16k(stop: () => Promise<void>): Promise<Float32Array> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  // Everything after getUserMedia is wrapped — including the AudioContext
  // construction itself — so a failure (unsupported sample rate, node
  // creation, …) can never leave the mic tracks running.
  let ctx: AudioContext | null = null;
  try {
    ctx = new AudioContext({ sampleRate: RATE });
    const src = ctx.createMediaStreamSource(stream);
    // Deprecated but dependency-free and universally supported; a
    // worklet would need a separate module file for the same capture.
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks: Float32Array[] = [];
    const ratio = ctx.sampleRate / RATE;
    proc.onaudioprocess = (ev) => {
      const ch = ev.inputBuffer.getChannelData(0);
      if (ratio === 1) {
        chunks.push(new Float32Array(ch));
      } else {
        const len = Math.floor(ch.length / ratio);
        const down = new Float32Array(len);
        for (let i = 0; i < len; i++) down[i] = ch[Math.floor(i * ratio)] ?? 0;
        chunks.push(down);
      }
    };

    src.connect(proc);
    // ScriptProcessor only pumps when it reaches a destination, but it must
    // not be audible: route through a muted gain so the mic is never played
    // back (echo/feedback while recording).
    const mute = ctx.createGain();
    mute.gain.value = 0;
    proc.connect(mute);
    mute.connect(ctx.destination);
    await stop();
    src.disconnect();
    proc.disconnect();
    const total = chunks.reduce((a, c) => a + c.length, 0);
    const out = new Float32Array(total);
    let off = 0;
    for (const c of chunks) {
      out.set(c, off);
      off += c.length;
    }

    return out;
  } finally {
    stream.getTracks().forEach((t) => t.stop());
    if (ctx !== null) await ctx.close();
  }
}

export function mountVoice(host: HTMLElement): void {
  host.innerHTML = "";
  const slug = document.createElement("input");
  slug.placeholder = "model slug";
  slug.value = loadModel();
  slug.addEventListener("change", () => safeStorageSet(MODEL_KEY, slug.value));
  const lang = document.createElement("input");
  lang.placeholder = "language (optional)";
  // TTS voice picker: populated from GET /v1/audio/voices (the loaded
  // backend's voice set; empty when that backend cannot enumerate voices).
  // Left empty = backend default voice.
  const voice = document.createElement("select");
  voice.setAttribute("aria-label", "voice");
  voice.append(new Option("voice (default)", ""));
  const voiceNote = document.createElement("p");
  voiceNote.style.color = "#cf222e";
  fetch("/v1/audio/voices")
    .then(async (res) => {
      if (!res.ok) throw new Error(`voices ${res.status}`);
      return (await res.json()) as { data?: { id: string; language: string; gender: string; }[]; };
    })
    .then((list) => {
      for (const v of list.data ?? []) {
        voice.append(new Option(`${v.id} (${v.language}/${v.gender})`, v.id));
      }
    })
    .catch((err: unknown) => {
      // The dropdown stays on "default", but the failure must be visible.
      voiceNote.textContent = `voices unavailable: ${errMessage(err)}`;
    });

  const btn = document.createElement("button");
  btn.textContent = "Record";
  const status = document.createElement("p");
  const player = document.createElement("audio");
  player.controls = true;
  // The voices note goes last: sibling code and tests address the status
  // line as the panel's first <p>.
  host.append(slug, lang, voice, btn, status, player, voiceNote);

  let stopFn: (() => void) | null = null;
  let objectUrl: string | null = null;
  btn.addEventListener("click", () => {
    if (stopFn) {
      stopFn();
      return;
    }

    safeStorageSet(MODEL_KEY, slug.value);
    // One controller per turn: its signal covers every fetch in the
    // transcribe → chat → synthesize chain, so Cancel frees the GPU slot
    // instead of letting the chain run on.
    const controller = new AbortController();
    const { signal } = controller;
    btn.textContent = "Stop";
    status.textContent = "recording…";
    const { promise: stopped, resolve: resolveStop } = Promise.withResolvers<void>();

    // While recording the button ends capture; once recording is done it
    // cancels the in-flight chain.
    stopFn = () => resolveStop();
    record16k(() => stopped)
      .then(async (samples) => {
        btn.textContent = "Cancel";
        stopFn = () => controller.abort();
        status.textContent = "transcribing…";
        const q = new URLSearchParams({ model: slug.value });
        if (lang.value.trim()) q.set("language", lang.value.trim());
        const tres = await fetch(`/v1/transcribe?${q}`, {
          method: "POST",
          headers: { "content-type": "audio/wav" },
          body: encodeWav(samples),
          signal,
        });

        if (!tres.ok) await responseError(tres, "transcribe");
        const t = (await tres.json()) as { text: string; };
        host.append(Object.assign(document.createElement("p"), { textContent: `you: ${t.text}` }));
        status.textContent = "chatting…";
        const cres = await fetch("/v1/chat", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            model: slug.value,
            messages: [{ role: "user", content: t.text }],
          }),
          signal,
        });

        if (!cres.ok) await responseError(cres, "chat");
        const c = (await cres.json()) as { text: string; };
        host.append(
          Object.assign(document.createElement("p"), { textContent: `assistant: ${c.text}` }),
        );

        status.textContent = "synthesizing…";
        const sres = await fetch("/v1/synthesize", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            model: slug.value,
            text: c.text,
            voice: voice.value || undefined,
          }),
          signal,
        });

        if (!sres.ok) await responseError(sres, "synthesize");
        const wav = new Blob([await sres.arrayBuffer()], { type: "audio/wav" });
        objectUrl = swapObjectUrl(objectUrl, wav);
        player.src = objectUrl;
        await player.play();
        status.textContent = "done";
      })
      .catch((err: unknown) => {
        // Cancel is the operator's abort, not a failure.
        status.textContent = signal.aborted ? "cancelled" : `error: ${errMessage(err)}`;
      })
      .finally(() => {
        stopFn = null;
        btn.textContent = "Record";
      });
  });
}
