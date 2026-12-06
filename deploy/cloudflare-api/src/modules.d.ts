declare module '*.wasm' {
  const module: WebAssembly.Module;
  export default module;
}
declare module '*engine.cjs' {
  export default function createEngine(module: WebAssembly.Module): {
    qccr_select(fragments: string, budget: number, query: string, overrides: string, preferred: string): string;
    memoryBytes(): number;
  };
}
