import { api, unwrap } from '@/api'

export interface AnalyzePayload {
  knowledge_base_id: string
  question: string
  top_k: number
  enable_counterfactual: boolean
  enable_correction: boolean
}

export const ragSecurityApi = {
  summary: async () => unwrap<any>(await api.get('/system/summary')),
  loadDemo: async () => unwrap<any>(await api.post('/system/load-demo')),
  knowledgeBases: async () => unwrap<any[]>(await api.get('/knowledge-bases')),
  createKnowledgeBase: async (payload: { id?: string; name: string; description?: string }) =>
    unwrap<any>(await api.post('/knowledge-bases', payload)),
  documents: async (kbId: string) => unwrap<any[]>(await api.get(`/knowledge-bases/${kbId}/documents`)),
  addTextDocument: async (kbId: string, payload: any) =>
    unwrap<any>(await api.post(`/knowledge-bases/${kbId}/documents/text`, payload)),
  uploadDocument: async (kbId: string, form: FormData) =>
    unwrap<any>(await api.post(`/knowledge-bases/${kbId}/documents/upload`, form)),
  analyze: async (payload: AnalyzePayload) => unwrap<any>(await api.post('/rag-security/analyze', payload)),
  v9Diagnose: async (payload: AnalyzePayload) => unwrap<any>(await api.post('/rag-security/v9/diagnose', payload)),
  sessions: async () => unwrap<any[]>(await api.get('/rag-security/sessions')),
  session: async (sessionId: string) => unwrap<any>(await api.get(`/rag-security/sessions/${sessionId}`)),
  sessionArtifact: async (sessionId: string, artifact: string) =>
    unwrap<any>(await api.get(`/rag-security/sessions/${sessionId}/${artifact}`)),
  models: async () => unwrap<any[]>(await api.get('/models')),
  modelMetrics: async (modelId: string) => unwrap<any>(await api.get(`/models/${modelId}/metrics`)),
  evaluationDatasets: async () => unwrap<any[]>(await api.get('/evaluation/datasets')),
  runEvaluation: async (payload: any) => unwrap<any>(await api.post('/evaluation/run', payload)),
  syntheticGenerate: async () => unwrap<any>(await api.post('/v7/synthetic-pilot/generate')),
  syntheticLatest: async () => unwrap<any>(await api.get('/v7/synthetic-pilot/latest')),
  syntheticSamples: async () => unwrap<any[]>(await api.get('/v7/synthetic-pilot/samples')),
  syntheticAnnotations: async () => unwrap<any[]>(await api.get('/v7/synthetic-pilot/annotations')),
  syntheticAdjudications: async () => unwrap<any[]>(await api.get('/v7/synthetic-pilot/adjudications')),
}
