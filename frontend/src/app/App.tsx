import { AppShell } from "../components/layout/AppShell";
import { QuantumAtmosphere } from "../components/layout/QuantumAtmosphere";
import { BenchmarkLabPage } from "../features/benchmark-lab/BenchmarkLabPage";
import { DiscoverSciencePage } from "../features/discover/DiscoverSciencePage";
import { GraphStudioPage } from "../features/graph-studio/GraphStudioPage";
import { GuidedExperimentPage } from "../features/guided/GuidedExperimentPage";
import { HomePage } from "../features/home/HomePage";
import { MlIntelligencePage } from "../features/ml-intelligence/MlIntelligencePage";
import { NoiseLabPage } from "../features/noise-lab/NoiseLabPage";
import { OverviewPage } from "../features/overview/OverviewPage";
import { QuantumLabPage } from "../features/quantum-lab/QuantumLabPage";
import { MyResultsPage } from "../features/results/MyResultsPage";
import { AppProvider, useAppState } from "./providers";

function ActivePage() {
  const { route } = useAppState();
  switch (route) {
    case "home":
      return <HomePage />;
    case "guided-experiment":
      return <GuidedExperimentPage />;
    case "my-results":
      return <MyResultsPage />;
    case "discover":
      return <DiscoverSciencePage />;
    case "overview":
      return <OverviewPage />;
    case "graph-studio":
      return <GraphStudioPage />;
    case "quantum-lab":
      return <QuantumLabPage />;
    case "ml-intelligence":
      return <MlIntelligencePage />;
    case "benchmark-lab":
      return <BenchmarkLabPage />;
    case "noise-lab":
      return <NoiseLabPage />;
  }
}

export function App() {
  return (
    <AppProvider>
      <QuantumAtmosphere />
      <AppShell>
        <ActivePage />
      </AppShell>
    </AppProvider>
  );
}
