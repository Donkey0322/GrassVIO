import { lazy } from 'react'
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom'
import { SiteLayout } from './components/layout/SiteLayout.tsx'
import { OverviewPage } from './routes/OverviewPage.tsx'
import { PipelinePage } from './routes/PipelinePage.tsx'

const DataPage = lazy(() => import('./routes/DataPage.tsx').then((module) => ({ default: module.DataPage })))
const DiscussionPage = lazy(() => import('./routes/DiscussionPage.tsx').then((module) => ({ default: module.DiscussionPage })))
const FeaturesPage = lazy(() => import('./routes/FeaturesPage.tsx').then((module) => ({ default: module.FeaturesPage })))
const ReliabilityPage = lazy(() => import('./routes/ReliabilityPage.tsx').then((module) => ({ default: module.ReliabilityPage })))
const ResourcesPage = lazy(() => import('./routes/ResourcesPage.tsx').then((module) => ({ default: module.ResourcesPage })))
const TrajectoriesPage = lazy(() => import('./routes/TrajectoriesPage.tsx').then((module) => ({ default: module.TrajectoriesPage })))
const WindPage = lazy(() => import('./routes/WindPage.tsx').then((module) => ({ default: module.WindPage })))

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
