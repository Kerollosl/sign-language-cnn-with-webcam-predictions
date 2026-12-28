// Loads a binary file. Some hosts, claude.ai artifacts among them, refuse unknown file types,
// so fall back to a base64 copy with .txt added to the name (made by "python demo.py --pack").
export async function loadBytes(url) {
  const plain = await fetch(url).catch(() => null);
  if (plain?.ok) return new Uint8Array(await plain.arrayBuffer());
  const copy = await fetch(`${url}.txt`);
  if (!copy.ok) throw new Error(`${new URL(url).pathname.split('/').pop()} did not load (${plain?.status ?? 'no answer'})`);
  return Uint8Array.from(atob((await copy.text()).trim()), (c) => c.charCodeAt(0));
}
