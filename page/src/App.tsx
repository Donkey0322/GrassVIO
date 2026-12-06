import { HashRouter, Navigate, Route, Routes } from 'react-router-dom'
import { SiteLayout } from './components/layout/SiteLayout.tsx'
import { DataPage } from './routes/DataPage.tsx'
import { DiscussionPage } from './routes/DiscussionPage.tsx'
import { FeaturesPage } from './routes/FeaturesPage.tsx'
import { OverviewPage } from './routes/OverviewPage.tsx'
import { PipelinePage } from './routes/PipelinePage.tsx'
import { ReliabilityPage } from './routes/ReliabilityPage.tsx'
import { ResourcesPage } from './routes/ResourcesPage.tsx'
import { TrajectoriesPage } from './routes/TrajectoriesPage.tsx'
import { WindPage } from './routes/WindPage.tsx'

export default function App() {
  return (
    <HashRouter>
      <Routes>
        <Route element={<SiteLayout />}>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/pipeline" element={<PipelinePage />} />
          <Route path="/data" element={<DataPage />} />
          <Route path="/results/features" element={<FeaturesPage />} />
          <Route path="/method/reliability" element={<ReliabilityPage />} />
          <Route path="/results/wind" element={<WindPage />} />
          <Route path="/results/trajectories" element={<TrajectoriesPage />} />
          <Route path="/discussion" element={<DiscussionPage />} />
          <Route path="/resources" element={<ResourcesPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </HashRouter>
  )
}
