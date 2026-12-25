/**
 * Minimal ESM JavaScript/Node 22+ SDK stub for the PNGC Compression API.
 */
export class PngcClient {
  constructor(baseUrl, apiKey) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.apiKey = apiKey;
  }

  async compressBlob(blob, filename = "image.png", options = {}) {
    const form = new FormData();
    form.append("file", blob, filename);
    for (const [k, v] of Object.entries(options)) {
      if (v !== undefined && v !== null) form.append(k, String(v));
    }
    const resp = await fetch(`${this.baseUrl}/v1/compress`, {
      method: "POST",
      headers: { Authorization: `Bearer ${this.apiKey}` },
      body: form,
    });
    if (!resp.ok) {
      throw new Error(`PNGC error ${resp.status}: ${await resp.text()}`);
    }
    if (options.output === "url") {
      return resp.json();
    }
    return {
      bytes: new Uint8Array(await resp.arrayBuffer()),
      originalSize: Number(resp.headers.get("X-Original-Size")),
      compressedSize: Number(resp.headers.get("X-Compressed-Size")),
      savingsPercent: Number(resp.headers.get("X-Savings-Percent")),
      qualityScore: Number(resp.headers.get("X-Quality-Score")),
      mode: resp.headers.get("X-Compression-Mode"),
    };
  }

  async compressUrl(imageUrl, options = {}) {
    const resp = await fetch(`${this.baseUrl}/v1/compress`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ url: imageUrl, ...options }),
    });
    if (!resp.ok) {
      throw new Error(`PNGC error ${resp.status}: ${await resp.text()}`);
    }
    return options.output === "url" ? resp.json() : new Uint8Array(await resp.arrayBuffer());
  }

  async getUsage() {
    const resp = await fetch(`${this.baseUrl}/v1/usage`, {
      headers: { Authorization: `Bearer ${this.apiKey}` },
    });
    if (!resp.ok) throw new Error(`PNGC error ${resp.status}`);
    return resp.json();
  }
}
