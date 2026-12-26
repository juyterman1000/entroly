// TypeScript definitions for Entroly Edge / WebAssembly loader (zero Node builtins).
import type * as WasmBindings from "../pkg/entroly_wasm";

export interface EdgeQccrCandidate {
  source: string;
  content: string;
}

export type EdgeEngineSurface = typeof WasmBindings & {
  EntrolyEngine: typeof WasmBindings.WasmEntrolyEngine;
  qccrSelect(
    fragments: EdgeQccrCandidate[] | string,
    query: string,
    budgetTokens?: number,
    overrides?: Record<string, unknown> | string,
    preferred?: string[] | string
  ): { selected: Array<Record<string, unknown>>; selected_count: number };
  memoryBytes(): number;
};

export type SyncWasmSource = WebAssembly.Module | BufferSource;
export type AsyncWasmSource =
  | WebAssembly.Module
  | BufferSource
  | Response
  | Promise<Response>;

export function createEdgeEngine(wasmSource: SyncWasmSource): EdgeEngineSurface;
export function createEdgeEngineAsync(wasmSource: AsyncWasmSource): Promise<EdgeEngineSurface>;
