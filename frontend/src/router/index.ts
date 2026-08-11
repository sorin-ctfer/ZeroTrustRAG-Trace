import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/interactive-rag-lab' },
    { path: '/dashboard', component: () => import('@/views/DashboardView.vue') },
    { path: '/security-overview', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/online-detection', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/knowledge-bases', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/retrieval-evidence', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/poison-detection', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/pseudo-consensus', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/causal-verification', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/propagation-graph', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/trusted-correction', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/evaluation-center', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/model-center', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/synthetic-drill', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/audit-logs', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/system-settings', component: () => import('@/views/RagSecurityWorkbench.vue') },
    { path: '/external-knowledge', component: () => import('@/views/ExternalKnowledgeView.vue') },
    { path: '/rag-training', component: () => import('@/views/RagTrainingView.vue') },
    { path: '/knowledge', component: () => import('@/views/KnowledgeView.vue') },
    { path: '/interactive-lab', redirect: '/interactive-rag-lab' },
    { path: '/interactive-rag-lab', component: () => import('@/views/InteractiveRagLab.vue') },
    { path: '/rag-model-governance', component: () => import('@/views/RagModelGovernanceView.vue') },
    { path: '/rag-attack-sandbox/:session_id?', component: () => import('@/views/RagAttackSandboxView.vue') },
    { path: '/rag-security-events/:security_event_id?', component: () => import('@/views/RagSecurityEventView.vue') },
    { path: '/poison-propagation/:session_id?', component: () => import('@/views/PoisonPropagationView.vue') },
    { path: '/interactive-correction/:session_id', component: () => import('@/views/InteractiveCorrectionView.vue') },
    { path: '/reports', component: () => import('@/views/ReportsView.vue') },
    { path: '/:pathMatch(.*)*', redirect: '/interactive-rag-lab' },
  ],
})

export default router
