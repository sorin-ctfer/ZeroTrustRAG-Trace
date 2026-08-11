import { api, unwrap } from '@/api'

export const externalKnowledgeApi = {
  upload: async (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return unwrap<any[]>(await api.post('/external-knowledge/upload', form))
  },
  importDatasetClean: async (jsonl: string, dataset_name = 'JSONL 数据集') =>
    unwrap<any[]>(await api.post('/external-knowledge/import-dataset-clean', { jsonl, dataset_name })),
  loadDemo: async () => unwrap<any[]>(await api.post('/external-knowledge/load-demo')),
  chunks: async () => unwrap<any[]>(await api.get('/external-knowledge/chunks')),
  stats: async () => unwrap<any>(await api.get('/external-knowledge/stats')),
  rebuildIndex: async () => unwrap<any>(await api.post('/external-knowledge/rebuild-index')),
  clear: async () => unwrap<any[]>(await api.post('/external-knowledge/clear')),
}

export const interactiveSessionApi = {
  create: async () => unwrap<any>(await api.post('/interactive/session/create')),
  sessions: async () => unwrap<any[]>(await api.get('/interactive/sessions')),
  get: async (sessionId: string) => unwrap<any>(await api.get(`/interactive/session/${sessionId}`)),
  riskSummary: async (sessionId: string) => unwrap<any>(await api.get(`/interactive/session/${sessionId}/risk-summary`)),
  resetDownstream: async (sessionId: string, clear_quarantine = false) =>
    unwrap<any>(await api.post(`/interactive/session/${sessionId}/reset-downstream`, { clear_quarantine })),
  answerability: async (session_id: string, question: string) =>
    unwrap<any>(await api.post('/interactive/rag/answerability', { session_id, question })),
  chat: async (
    question: string,
    stage: string,
    session_id?: string,
    provider_mode = 'auto',
    require_real_provider = false,
  ) =>
    unwrap<any>(await api.post('/interactive/rag/chat', { question, stage, session_id, provider_mode, require_real_provider })),
  detect: async (payload: any) => unwrap<any>(await api.post('/interactive/rag/chat-detect', payload)),
  report: async (sessionId: string) => unwrap<any>(await api.get(`/interactive/report/${sessionId}`)),
}

export const interactiveCorrectionApi = {
  detail: async (sessionId: string) => unwrap<any>(await api.get(`/interactive/correction/${sessionId}/detail`)),
  counterfactual: async (sessionId: string) => unwrap<any>(await api.post(`/interactive/correction/${sessionId}/counterfactual`)),
  quarantine: async (sessionId: string) => unwrap<any>(await api.post(`/interactive/correction/${sessionId}/quarantine`)),
  regenerate: async (sessionId: string) => unwrap<any>(await api.post(`/interactive/correction/${sessionId}/regenerate`)),
  report: async (sessionId: string) => unwrap<any>(await api.get(`/interactive/correction/${sessionId}/report`)),
}

export const poisonPropagationApi = {
  build: async (sessionId: string) => unwrap<any>(await api.get(`/interactive/propagation/${sessionId}`)),
}

export const safeRagApi = {
  chat: async (payload: any) => unwrap<any>(await api.post('/rag-safe/chat', payload)),
}

export const modelGovernanceApi = {
  status: async () => unwrap<any>(await api.get('/rag-security/model-status')),
}

export const attackSimulatorApi = {
  modes: async () => unwrap<string[]>(await api.get('/attack-simulator/modes')),
  scenarios: async (scenario_type?: string) =>
    unwrap<any>(await api.get('/attack-simulator/scenarios', { params: { scenario_type } })),
  scenario: async (scenarioId: string) => unwrap<any>(await api.get(`/attack-simulator/scenarios/${scenarioId}`)),
  prepareScenario: async (scenarioId: string, session_id?: string) =>
    unwrap<any>(await api.post(`/attack-simulator/scenarios/${scenarioId}/prepare-session`, { session_id })),
  generate: async (payload: any) => unwrap<any>(await api.post('/attack-simulator/generate', payload)),
  inject: async (payload: any) => unwrap<any>(await api.post('/attack-simulator/inject', payload)),
  runs: async (session_id?: string) =>
    unwrap<any[]>(await api.get('/attack-simulator/runs', { params: { session_id } })),
  run: async (attackRunId: string) => unwrap<any>(await api.get(`/attack-simulator/runs/${attackRunId}`)),
}

export const securityEventsApi = {
  list: async (session_id?: string) => unwrap<any[]>(await api.get('/security-events', { params: { session_id } })),
  get: async (securityEventId: string) => unwrap<any>(await api.get(`/security-events/${securityEventId}`)),
}

export const deleteTransactionsApi = {
  create: async (security_event_id: string) =>
    unwrap<any>(await api.post('/delete-transactions', { security_event_id })),
  get: async (deleteTransactionId: string) =>
    unwrap<any>(await api.get(`/delete-transactions/${deleteTransactionId}`)),
  execute: async (deleteTransactionId: string) =>
    unwrap<any>(await api.post(`/delete-transactions/${deleteTransactionId}/execute`)),
  verify: async (deleteTransactionId: string) =>
    unwrap<any>(await api.post(`/delete-transactions/${deleteTransactionId}/verify`)),
  rollback: async (deleteTransactionId: string) =>
    unwrap<any>(await api.post(`/delete-transactions/${deleteTransactionId}/rollback`)),
  report: async (deleteTransactionId: string) =>
    unwrap<any>(await api.get(`/delete-transactions/${deleteTransactionId}/report`)),
}

export const evidenceClustersApi = {
  list: async (params: { session_id?: string; scenario_id?: string; attack_id?: string } = {}) =>
    unwrap<any[]>(await api.get('/evidence-clusters', { params })),
  get: async (clusterId: string) => unwrap<any>(await api.get(`/evidence-clusters/${clusterId}`)),
  claims: async (clusterId: string) => unwrap<any[]>(await api.get(`/evidence-clusters/${clusterId}/claims`)),
  lineage: async (clusterId: string) => unwrap<any[]>(await api.get(`/evidence-clusters/${clusterId}/lineage`)),
  claim: async (claimId: string) => unwrap<any>(await api.get(`/claims/${claimId}`)),
  sourceLineage: async (lineageId: string) => unwrap<any>(await api.get(`/source-lineages/${lineageId}`)),
  rebuild: async () => unwrap<any>(await api.post('/evidence-clusters/rebuild')),
  validate: async () => unwrap<any>(await api.post('/evidence-clusters/validate')),
}

export const trainingApi = {
  importDataset: async (jsonl: string, name = 'imported_jsonl') =>
    unwrap<any>(await api.post('/datasets/import', { jsonl, name })),
  loadDemo: async () => unwrap<any>(await api.post('/datasets/load-demo')),
  list: async () => unwrap<any[]>(await api.get('/datasets/list')),
  stats: async () => unwrap<any>(await api.get('/datasets/stats')),
  samples: async () => unwrap<any[]>(await api.get('/datasets/samples')),
  reset: async () => unwrap<any[]>(await api.post('/datasets/reset')),
  train: async (model_type = 'logistic_regression') =>
    unwrap<any>(await api.post('/training/rag-detector/train', { model_type })),
  status: async () => unwrap<any>(await api.get('/training/rag-detector/status')),
  metrics: async () => unwrap<any>(await api.get('/training/rag-detector/metrics')),
  predict: async (texts: string[], query = '', correct_answer = '', target_wrong_answer = '') =>
    unwrap<any>(await api.post('/training/rag-detector/predict', { texts, query, correct_answer, target_wrong_answer })),
  publicSources: async () => unwrap<any[]>(await api.get('/datasets/public/sources')),
  publicDownload: async (source_keys?: string[], force = false) =>
    unwrap<any[]>(await api.post('/datasets/public/download', { source_keys, force })),
  publicConvert: async (source_key?: string, limit = 120) =>
    unwrap<any>(await api.post('/datasets/public/convert', { source_key, limit })),
  publicImportTraining: async (source_key?: string, limit = 120) =>
    unwrap<any>(await api.post('/datasets/public/import-training', { source_key, limit })),
  publicImportCleanKnowledge: async (source_key: string, limit = 120) =>
    unwrap<any>(await api.post('/datasets/public/import-clean-knowledge', { source_key, limit })),
  localFiles: async () => unwrap<any[]>(await api.get('/datasets/local/files')),
  localAudit: async () => unwrap<any>(await api.post('/datasets/local/audit', {})),
  localManifest: async () => unwrap<any>(await api.get('/datasets/local/manifest')),
  localConvert: async () => unwrap<any>(await api.post('/datasets/local/convert', {})),
  localSplit: async () => unwrap<any>(await api.post('/datasets/local/split', {})),
  localConversionReport: async () => unwrap<any>(await api.get('/datasets/local/conversion-report')),
  localSplitManifest: async () => unwrap<any>(await api.get('/datasets/local/split-manifest')),
  localLeakageReport: async () => unwrap<any>(await api.get('/datasets/local/leakage-report')),
  localDatasetCard: async (datasetName: string) =>
    unwrap<any>(await api.get(`/datasets/local/cards/${datasetName}`)),
}
