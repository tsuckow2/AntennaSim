import { Routes, Route } from "react-router-dom";
import { SimulatorPage } from "./pages/SimulatorPage";
import { EditorPage } from "./pages/EditorPage";
import { ParametricEditorPage } from "./pages/ParametricEditorPage";
import { LibraryPage } from "./pages/LibraryPage";
import { ReferenceAntennasPage } from "./pages/ReferenceAntennasPage";
import { LearnPage } from "./pages/LearnPage";
import { AboutPage } from "./pages/AboutPage";
import { NotFoundPage } from "./pages/NotFoundPage";

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<SimulatorPage />} />
      <Route path="/editor" element={<EditorPage />} />
      <Route path="/parametric" element={<ParametricEditorPage />} />
      <Route path="/library" element={<LibraryPage />} />
      <Route path="/references" element={<ReferenceAntennasPage />} />
      <Route path="/learn" element={<LearnPage />} />
      <Route path="/about" element={<AboutPage />} />
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  );
}
