import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "../api/client";
import { ApiClientError } from "../api/errors";
import type {
  ApiHealthResponse,
  ApiMetadataResponse,
  ExactMaxCutResponse,
  GraphFamily,
  GraphRecordResponse,
  QaoaOptimizeResponse,
  RankCandidatesResponse,
} from "../api/schema";

export type ExperienceMode = "guided" | "research";

export type PageRoute =
  | "home"
  | "guided-experiment"
  | "my-results"
  | "discover"
  | "overview"
  | "graph-studio"
  | "quantum-lab"
  | "ml-intelligence"
  | "benchmark-lab"
  | "noise-lab";

export interface SessionExperimentEntry {
  id: string;
  timestampIso: string;
  graphName: string;
  graphId: string;
  qaoa: QaoaOptimizeResponse;
  exact: ExactMaxCutResponse | null;
}

const MODE_STORAGE_KEY = "graphpilot_experience_mode";

const GUIDED_ONLY_ROUTES: ReadonlySet<PageRoute> = new Set([
  "home",
  "guided-experiment",
  "my-results",
  "discover",
]);

function readInitialMode(): ExperienceMode {
  try {
    const stored = globalThis.localStorage?.getItem(MODE_STORAGE_KEY);
    return stored === "research" ? "research" : "guided";
  } catch {
    return "guided";
  }
}

interface AppContextValue {
  mode: ExperienceMode;
  setMode: (mode: ExperienceMode) => void;

  route: PageRoute;
  setRoute: (route: PageRoute) => void;

  health: ApiHealthResponse | null;
  meta: ApiMetadataResponse | null;
  statusLoading: boolean;
  statusError: string | null;
  refreshStatus: () => Promise<void>;

  selectedGraph: GraphRecordResponse | null;
  selectedFamily: GraphFamily | null;
  setSelectedGraph: (record: GraphRecordResponse | null, family?: GraphFamily | null) => void;

  exactResult: ExactMaxCutResponse | null;
  setExactResult: (res: ExactMaxCutResponse | null) => void;

  qaoaResult: QaoaOptimizeResponse | null;
  setQaoaResult: (res: QaoaOptimizeResponse | null) => void;

  mlResult: RankCandidatesResponse | null;
  setMlResult: (res: RankCandidatesResponse | null) => void;

  sessionResults: SessionExperimentEntry[];
  recordSessionResult: (
    graph: GraphRecordResponse,
    qaoa: QaoaOptimizeResponse,
    exact: ExactMaxCutResponse | null,
  ) => void;

  clearGraphResults: () => void;
}

const AppContext = createContext<AppContextValue | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [mode, setModeState] = useState<ExperienceMode>(readInitialMode);
  const [route, setRoute] = useState<PageRoute>(() =>
    readInitialMode() === "research" ? "overview" : "home",
  );
  const [health, setHealth] = useState<ApiHealthResponse | null>(null);
  const [meta, setMeta] = useState<ApiMetadataResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState<boolean>(true);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [selectedGraph, setSelectedGraphState] = useState<GraphRecordResponse | null>(null);
  const [selectedFamily, setSelectedFamily] = useState<GraphFamily | null>(null);
  const [exactResult, setExactResult] = useState<ExactMaxCutResponse | null>(null);
  const [qaoaResult, setQaoaResult] = useState<QaoaOptimizeResponse | null>(null);
  const [mlResult, setMlResult] = useState<RankCandidatesResponse | null>(null);
  const [sessionResults, setSessionResults] = useState<SessionExperimentEntry[]>([]);

  const setMode = useCallback((nextMode: ExperienceMode) => {
    setModeState(nextMode);
    try {
      globalThis.localStorage?.setItem(MODE_STORAGE_KEY, nextMode);
    } catch {
      // Ignore storage errors in restricted contexts
    }
    setRoute((curr) => {
      if (nextMode === "research" && GUIDED_ONLY_ROUTES.has(curr)) {
        return "overview";
      }
      if (nextMode === "guided" && curr === "overview") {
        return "home";
      }
      return curr;
    });
  }, []);

  const refreshStatus = useCallback(async () => {
    setStatusLoading(true);
    setStatusError(null);
    try {
      const [h, m] = await Promise.all([api.getHealth(), api.getMeta()]);
      setHealth(h);
      setMeta(m);
    } catch (err) {
      setHealth(null);
      setMeta(null);
      setStatusError(
        err instanceof ApiClientError
          ? err.message
          : "Unable to connect to the local GraphPilot backend.",
      );
    } finally {
      setStatusLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  const clearGraphResults = useCallback(() => {
    setExactResult(null);
    setQaoaResult(null);
    setMlResult(null);
  }, []);

  // Invalidate stale graph-specific results whenever selected graph changes.
  const setSelectedGraph = useCallback(
    (record: GraphRecordResponse | null, family?: GraphFamily | null) => {
      setSelectedGraphState((prev) => {
        if (prev?.graph_id !== record?.graph_id) {
          setExactResult(null);
          setQaoaResult(null);
          setMlResult(null);
        }
        return record;
      });
      if (family !== undefined) {
        setSelectedFamily(family);
      } else if (record?.family) {
        setSelectedFamily(record.family as GraphFamily);
      } else {
        setSelectedFamily(null);
      }
    },
    [],
  );

  const recordSessionResult = useCallback(
    (
      graph: GraphRecordResponse,
      qaoa: QaoaOptimizeResponse,
      exact: ExactMaxCutResponse | null,
    ) => {
      const entry: SessionExperimentEntry = {
        id: `${graph.graph_id.slice(0, 8)}-${Date.now()}`,
        timestampIso: new Date().toISOString(),
        graphName: graph.graph.name,
        graphId: graph.graph_id,
        qaoa,
        exact,
      };
      setSessionResults((prev) => [entry, ...prev].slice(0, 20));
    },
    [],
  );

  return (
    <AppContext.Provider
      value={{
        mode,
        setMode,
        route,
        setRoute,
        health,
        meta,
        statusLoading,
        statusError,
        refreshStatus,
        selectedGraph,
        selectedFamily,
        setSelectedGraph,
        exactResult,
        setExactResult,
        qaoaResult,
        setQaoaResult,
        mlResult,
        setMlResult,
        sessionResults,
        recordSessionResult,
        clearGraphResults,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useAppState(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error("useAppState must be used inside AppProvider");
  return ctx;
}
