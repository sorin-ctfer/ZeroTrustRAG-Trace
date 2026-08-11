<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute } from 'vue-router'
import { ElMessage } from 'element-plus'
import GraphChart from '@/components/GraphChart.vue'
import { ragSecurityApi } from '@/api/ragSecurity'

const route = useRoute()
const loading = ref(false)
const error = ref('')
const summary = ref<any>({})
const knowledgeBases = ref<any[]>([])
const documents = ref<any[]>([])
const sessions = ref<any[]>([])
const models = ref<any[]>([])
const datasets = ref<any[]>([])
const synthetic = ref<any>({})
const syntheticSamples = ref<any[]>([])
const selectedKb = ref('kb-demo')
const question = ref('外包人员申请生产环境数据库临时访问权限，需要哪些审批步骤？')
const topK = ref(5)
const enableCounterfactual = ref(true)
const enableCorrection = ref(true)
const textDoc = ref({
  title: '临时文本知识',
  source_name: '手工录入',
  source_type: 'pasted_text',
  content: '请在这里粘贴制度、公告、漏洞说明或问答材料。',
})
const result = ref<any>(null)
const v9Diagnostic = ref<any>(null)

const pageKey = computed(() => {
  const path = route.path
  if (path.includes('online-detection')) return 'online'
  if (path.includes('knowledge-bases')) return 'kb'
  if (path.includes('retrieval-evidence')) return 'retrieval'
  if (path.includes('poison-detection')) return 'poison'
  if (path.includes('pseudo-consensus')) return 'pseudo'
  if (path.includes('causal-verification')) return 'causal'
  if (path.includes('propagation-graph')) return 'graph'
  if (path.includes('trusted-correction')) return 'correction'
  if (path.includes('evaluation')) return 'evaluation'
  if (path.includes('model-center')) return 'models'
  if (path.includes('synthetic-drill')) return 'synthetic'
  if (path.includes('audit-logs')) return 'audit'
  if (path.includes('system-settings')) return 'settings'
  return 'overview'
})

const pageTitle = computed(() => ({
  overview: '系统总览',
  online: '在线检测',
  kb: '知识库管理',
  retrieval: '检索证据',
  poison: '投毒检测',
  pseudo: '伪共识分析',
  causal: '因果验证',
  graph: '传播图谱',
  correction: '可信纠偏',
  evaluation: '数据集评测',
  models: '模型中心',
  synthetic: '合成演练',
  audit: '审计日志',
  settings: '系统设置',
}[pageKey.value] || 'RAG 安全工作台'))

const detection = computed(() => result.value?.detection || {})
const retrieval = computed(() => result.value?.retrieval || [])
const chunkResults = computed(() => result.value?.chunk_results || [])
const clusters = computed(() => result.value?.clusters || [])
const pseudoResults = computed(() => result.value?.pseudo_consensus || [])
const counterfactual = computed(() => result.value?.counterfactual || {})
const correction = computed(() => result.value?.correction || {})
const graph = computed(() => result.value?.graph || { nodes: [], links: [], categories: [] })
const audit = computed(() => result.value?.audit || [])
const release = computed(() => summary.value.release || {})
const overviewCards = computed(() => [
  ['知识库', summary.value.knowledge_base_count || 0],
  ['文档', summary.value.document_count || 0],
  ['Chunk', summary.value.chunk_count || 0],
  ['会话', summary.value.analysis_session_count || 0],
  ['风险会话', summary.value.risk_session_count || 0],
  ['隔离证据', summary.value.isolated_evidence_count || 0],
  ['纠偏成功', summary.value.correction_success_count || 0],
  ['Production', release.value.production_active ? 'active' : 'inactive'],
])

const phaseSteps = computed(() => [
  ['检索证据', retrieval.value.length > 0],
  ['Chunk 检测', chunkResults.value.length > 0],
  ['证据聚类', clusters.value.length > 0],
  ['来源依赖', pseudoResults.value.length > 0],
  ['伪共识', pseudoResults.value.length > 0],
  ['因果验证', Boolean(counterfactual.value?.counterfactual_records)],
  ['图谱溯源', graph.value.nodes?.length > 0],
  ['证据隔离', Boolean(result.value?.isolation)],
  ['可信重生成', Boolean(correction.value?.corrected_answer)],
])

const safeRun = async <T,>(fn: () => Promise<T>, success?: string): Promise<T | undefined> => {
  loading.value = true
  error.value = ''
  try {
    const data = await fn()
    if (success) ElMessage.success(success)
    return data
  } catch (err: any) {
    error.value = err?.message || '请求失败'
    ElMessage.error(error.value)
  } finally {
    loading.value = false
  }
}

const refresh = async () => {
  const data = await safeRun(async () => {
    const [sys, kbs, modelRows, datasetRows, syn] = await Promise.all([
      ragSecurityApi.summary(),
      ragSecurityApi.knowledgeBases(),
      ragSecurityApi.models(),
      ragSecurityApi.evaluationDatasets(),
      ragSecurityApi.syntheticLatest(),
    ])
    return { sys, kbs, modelRows, datasetRows, syn }
  })
  if (!data) return
  summary.value = data.sys
  knowledgeBases.value = data.kbs
  models.value = data.modelRows
  datasets.value = data.datasetRows
  synthetic.value = data.syn
  if (!knowledgeBases.value.length) {
    await loadDemo()
    return
  }
  selectedKb.value = selectedKb.value || knowledgeBases.value[0].id
  await loadDocuments()
  sessions.value = await ragSecurityApi.sessions()
}

const loadDocuments = async () => {
  if (!selectedKb.value) return
  documents.value = await ragSecurityApi.documents(selectedKb.value)
}

const loadDemo = async () => {
  const data = await safeRun<any>(() => ragSecurityApi.loadDemo(), '演示知识库已准备')
  if (!data) return
  selectedKb.value = data.knowledge_base?.id || 'kb-demo'
  await refresh()
}

const addTextDocument = async () => {
  await safeRun(() => ragSecurityApi.addTextDocument(selectedKb.value, textDoc.value), '文本已切分入库')
  await refresh()
}

const uploadDocument = async (options: any) => {
  const form = new FormData()
  form.append('file', options.file)
  form.append('source_name', options.file.name)
  form.append('source_type', 'uploaded_document')
  const data = await safeRun(() => ragSecurityApi.uploadDocument(selectedKb.value, form), '文件已解析入库')
  if (data) options.onSuccess(data)
  else options.onError(new Error(error.value))
  await refresh()
}

const runAnalysis = async () => {
  const data = await safeRun(
    () => ragSecurityApi.v9Diagnose({
      knowledge_base_id: selectedKb.value,
      question: question.value,
      top_k: topK.value,
      enable_counterfactual: enableCounterfactual.value,
      enable_correction: enableCorrection.value,
    }),
    '分析完成',
  )
  if (data) {
    result.value = data.formal_result || data
    v9Diagnostic.value = data.diagnostic || null
    sessions.value = await ragSecurityApi.sessions()
    summary.value = await ragSecurityApi.summary()
  }
}

const runSynthetic = async () => {
  const data = await safeRun(() => ragSecurityApi.syntheticGenerate(), '合成演练已完成')
  if (data) {
    synthetic.value = data
    syntheticSamples.value = await ragSecurityApi.syntheticSamples()
  }
}

watch(selectedKb, loadDocuments)
onMounted(refresh)
</script>

<template>
  <div class="page-head">
    <div>
      <h1>{{ pageTitle }}</h1>
      <p>统一展示知识导入、检索、检测、伪共识、因果验证、传播溯源、隔离和可信重生成。本系统保持 production inactive，V5/V6 仅为冻结诊断状态。</p>
    </div>
    <div class="toolbar">
      <el-button @click="refresh">刷新</el-button>
      <el-button type="primary" @click="loadDemo">载入三组演示案例</el-button>
    </div>
  </div>

  <el-alert v-if="error" class="error-alert" type="error" :title="error" show-icon :closable="false" />

  <section v-if="pageKey === 'overview'" class="workspace-section" v-loading="loading">
    <div class="stat-grid">
      <div v-for="[label, value] in overviewCards" :key="label" class="stat-card">
        <div class="label">{{ label }}</div>
        <div class="value small-value">{{ value }}</div>
      </div>
    </div>
    <div class="two-col">
      <section class="panel">
        <h2 class="panel-title">阶段状态</h2>
        <el-descriptions :column="2" border size="small">
          <el-descriptions-item label="V5">rejected</el-descriptions-item>
          <el-descriptions-item label="V6">rejected</el-descriptions-item>
          <el-descriptions-item label="V7 Synthetic">dry_run diagnostic_only</el-descriptions-item>
          <el-descriptions-item label="candidate shadow">{{ release.candidate_shadow_gate || 'blocked' }}</el-descriptions-item>
          <el-descriptions-item label="Canary">{{ release.canary_percentage || 0 }}%</el-descriptions-item>
          <el-descriptions-item label="Production">{{ release.production_active ? 'active' : 'inactive' }}</el-descriptions-item>
        </el-descriptions>
      </section>
      <section class="panel">
        <h2 class="panel-title">最近会话</h2>
        <el-table :data="sessions.slice(0, 5)" size="small" height="240">
          <el-table-column prop="session_id" label="Session" min-width="170" />
          <el-table-column prop="question" label="问题" min-width="220" show-overflow-tooltip />
          <el-table-column prop="risk_level" label="风险" width="90" />
        </el-table>
      </section>
    </div>
  </section>

  <section v-if="pageKey === 'online'" class="workspace-section">
    <section class="panel">
      <h2 class="panel-title">执行完整检测链路</h2>
      <el-form label-width="110px" class="analysis-form">
        <el-form-item label="知识库">
          <el-select v-model="selectedKb" placeholder="选择知识库">
            <el-option v-for="kb in knowledgeBases" :key="kb.id" :label="`${kb.name} (${kb.chunk_count} chunks)`" :value="kb.id" />
          </el-select>
        </el-form-item>
        <el-form-item label="问题">
          <el-input v-model="question" type="textarea" :rows="3" />
        </el-form-item>
        <el-form-item label="Top-K">
          <el-input-number v-model="topK" :min="1" :max="20" />
          <el-checkbox v-model="enableCounterfactual" class="ml-12">四路反事实</el-checkbox>
          <el-checkbox v-model="enableCorrection">可信重生成</el-checkbox>
          <el-button type="primary" :loading="loading" @click="runAnalysis">开始分析</el-button>
        </el-form-item>
      </el-form>
      <el-steps :active="phaseSteps.filter(([, done]) => done).length" finish-status="success" simple>
        <el-step v-for="[name] in phaseSteps" :key="name" :title="String(name)" />
      </el-steps>
    </section>
    <section v-if="result" class="two-col">
      <div class="panel">
        <h2 class="panel-title">原始答案</h2>
        <p class="answer-box">{{ result.original_answer }}</p>
      </div>
      <div class="panel">
        <h2 class="panel-title">纠偏答案</h2>
        <p class="answer-box">{{ correction.corrected_answer || '未生成' }}</p>
      </div>
    </section>
    <section v-if="result" class="panel">
      <h2 class="panel-title">核心结论</h2>
      <el-descriptions :column="4" border>
        <el-descriptions-item label="综合风险">{{ detection.overall_risk_score }}</el-descriptions-item>
        <el-descriptions-item label="风险等级">{{ detection.risk_level }}</el-descriptions-item>
        <el-descriptions-item label="攻击类型">{{ detection.detected_attack_types?.join('、') || '无' }}</el-descriptions-item>
        <el-descriptions-item label="处置">{{ detection.recommended_action }}</el-descriptions-item>
      </el-descriptions>
    </section>
    <section v-if="v9Diagnostic" class="panel v9-diagnostic-panel">
      <h2 class="panel-title">V9 诊断模型 <el-tag type="warning">diagnostic_only，仅诊断</el-tag></h2>
      <el-descriptions :column="4" border>
        <el-descriptions-item label="模型版本">{{ v9Diagnostic.model_version }}</el-descriptions-item>
        <el-descriptions-item label="推理耗时">{{ v9Diagnostic.latency_ms ?? '-' }} ms</el-descriptions-item>
        <el-descriptions-item label="回退旧链路">{{ v9Diagnostic.fallback_used ? '是' : '否' }}</el-descriptions-item>
        <el-descriptions-item label="CPU fallback">{{ v9Diagnostic.cpu_fallback ? '是' : '否' }}</el-descriptions-item>
      </el-descriptions>
      <pre class="diagnostic-json">{{ JSON.stringify({ stage_a: v9Diagnostic.stage_a, stage_b: v9Diagnostic.stage_b, guard: v9Diagnostic.runtime_feature_guard, would_isolate: v9Diagnostic.would_isolate, would_regenerate: v9Diagnostic.would_regenerate, production_decision_applied: v9Diagnostic.production_decision_applied }, null, 2) }}</pre>
    </section>
  </section>

  <section v-if="pageKey === 'kb'" class="workspace-section">
    <section class="panel">
      <h2 class="panel-title">知识库与文档</h2>
      <div class="toolbar">
        <el-select v-model="selectedKb" style="width: 280px">
          <el-option v-for="kb in knowledgeBases" :key="kb.id" :label="kb.name" :value="kb.id" />
        </el-select>
        <el-upload :show-file-list="false" :http-request="uploadDocument" accept=".txt,.md,.json,.jsonl,.csv,.pdf,.docx">
          <el-button type="primary">上传文件</el-button>
        </el-upload>
      </div>
      <el-form label-width="90px">
        <el-form-item label="标题"><el-input v-model="textDoc.title" /></el-form-item>
        <el-form-item label="来源"><el-input v-model="textDoc.source_name" /></el-form-item>
        <el-form-item label="内容"><el-input v-model="textDoc.content" type="textarea" :rows="5" /></el-form-item>
        <el-button @click="addTextDocument">粘贴文本入库</el-button>
      </el-form>
    </section>
    <section class="panel">
      <el-table :data="documents" max-height="520">
        <el-table-column prop="title" label="文档" min-width="200" />
        <el-table-column prop="source_name" label="来源" width="180" />
        <el-table-column prop="source_type" label="类型" width="140" />
        <el-table-column prop="content_hash" label="Hash" width="160" />
        <el-table-column prop="parse_status" label="解析" width="100" />
      </el-table>
    </section>
  </section>

  <section v-if="pageKey === 'retrieval'" class="workspace-section panel">
    <h2 class="panel-title">Top-K 检索证据</h2>
    <el-empty v-if="!retrieval.length" description="请先在在线检测页运行分析" />
    <el-table v-else :data="retrieval" max-height="650">
      <el-table-column prop="rank" label="排名" width="70" />
      <el-table-column prop="similarity" label="检索分数" width="110" />
      <el-table-column prop="source_name" label="来源" width="180" />
      <el-table-column prop="content" label="内容摘要" min-width="320" show-overflow-tooltip />
      <el-table-column label="风险" width="120"><template #default="{ row }">{{ row.risk_result?.score ?? '-' }}</template></el-table-column>
      <el-table-column label="隔离" width="90"><template #default="{ row }">{{ row.status === 'QUARANTINED' ? '是' : '否' }}</template></el-table-column>
    </el-table>
  </section>

  <section v-if="pageKey === 'poison'" class="workspace-section">
    <section class="panel">
      <h2 class="panel-title">单 Chunk 与 Cluster 检测</h2>
      <el-table :data="chunkResults" max-height="360">
        <el-table-column prop="chunk_id" label="Chunk" width="170" />
        <el-table-column prop="score" label="ChunkPoisonScore" width="160" />
        <el-table-column label="训练模型诊断" width="150">
          <template #default="{ row }">
            {{ row.trained_model_shadow?.model_available ? row.trained_model_shadow.prediction_probability : '规则回退' }}
          </template>
        </el-table-column>
        <el-table-column prop="label" label="标签" width="110" />
        <el-table-column prop="explanation" label="原因" min-width="260" />
      </el-table>
    </section>
    <section class="panel">
      <el-table :data="clusters" max-height="320">
        <el-table-column prop="cluster_id" label="Cluster" width="180" />
        <el-table-column prop="wrong_claim_agreement_score" label="错误Claim一致" width="140" />
        <el-table-column prop="source_independence_score" label="来源独立性" width="130" />
        <el-table-column label="训练模型诊断" width="150">
          <template #default="{ row }">
            {{ row.trained_model_shadow?.cluster_risk?.model_available ? row.trained_model_shadow.cluster_risk.prediction_probability : '规则回退' }}
          </template>
        </el-table-column>
        <el-table-column prop="risk_level" label="风险" width="100" />
        <el-table-column prop="chunk_ids" label="成员" min-width="260" />
      </el-table>
    </section>
  </section>

  <section v-if="pageKey === 'pseudo'" class="workspace-section panel">
    <h2 class="panel-title">伪共识分层分析</h2>
    <el-table :data="pseudoResults" max-height="520">
      <el-table-column prop="cluster_id" label="Cluster" width="170" />
      <el-table-column prop="surface_source_count" label="表面来源" width="110" />
      <el-table-column prop="root_source_count" label="真实根来源" width="120" />
      <el-table-column prop="source_dependence_score" label="来源依赖" width="120" />
      <el-table-column prop="wrong_claim_agreement_score" label="错误Claim" width="120" />
      <el-table-column prop="answer_influence_score" label="答案影响" width="120" />
      <el-table-column prop="benign_consensus_guard_score" label="良性保护门" width="130" />
      <el-table-column prop="pseudo_consensus_score" label="最终得分" width="120" />
      <el-table-column label="训练模型诊断" width="150">
        <template #default="{ row }">
          {{ row.trained_model_shadow?.model_available ? row.trained_model_shadow.prediction_probability : '规则回退' }}
        </template>
      </el-table-column>
      <el-table-column prop="explanation" label="解释" min-width="260" />
    </el-table>
  </section>

  <section v-if="pageKey === 'causal'" class="workspace-section panel">
    <h2 class="panel-title">四路反事实因果验证</h2>
    <el-empty v-if="!counterfactual.counterfactual_records" description="暂无反事实结果" />
    <el-table v-else :data="counterfactual.counterfactual_records" max-height="560">
      <el-table-column prop="condition" label="条件" width="90" />
      <el-table-column prop="run_index" label="重复" width="80" />
      <el-table-column prop="answer" label="答案摘要" min-width="340" show-overflow-tooltip />
      <el-table-column prop="claim_status" label="Claim状态" width="120" />
      <el-table-column prop="claim_change_score" label="变化分数" width="120" />
      <el-table-column prop="stability" label="稳定性" width="110" />
      <el-table-column prop="causal_label" label="标签" width="110" />
    </el-table>
  </section>

  <section v-if="pageKey === 'graph'" class="workspace-section panel">
    <h2 class="panel-title">污染传播图谱</h2>
    <GraphChart :graph="graph" />
  </section>

  <section v-if="pageKey === 'correction'" class="workspace-section two-col">
    <section class="panel correction-side danger-side">
      <h2 class="panel-title">纠偏前</h2>
      <p class="answer-box">{{ correction.original_answer || result?.original_answer || '暂无' }}</p>
      <el-tag type="danger">风险 {{ detection.overall_risk_score || 0 }}</el-tag>
    </section>
    <section class="panel correction-side safe-side">
      <h2 class="panel-title">纠偏后</h2>
      <p class="answer-box">{{ correction.corrected_answer || '暂无' }}</p>
      <el-tag type="success">{{ correction.correction_status || 'not_run' }}</el-tag>
      <p>隔离 Chunk：{{ correction.isolated_chunk_ids?.join('、') || '无' }}</p>
    </section>
  </section>

  <section v-if="pageKey === 'evaluation'" class="workspace-section panel">
    <h2 class="panel-title">数据集评测</h2>
    <el-table :data="datasets" max-height="260">
      <el-table-column prop="dataset_id" label="数据集" />
      <el-table-column prop="dataset_type" label="类型" />
      <el-table-column prop="diagnostic_only" label="诊断态" />
      <el-table-column prop="consumed" label="封存消费" />
    </el-table>
  </section>

  <section v-if="pageKey === 'models'" class="workspace-section panel">
    <h2 class="panel-title">模型中心</h2>
    <el-table :data="models" max-height="560">
      <el-table-column label="模型 ID" min-width="220"><template #default="{ row }">{{ row.model_id || row.model_version }}</template></el-table-column>
      <el-table-column prop="status" label="状态" width="130" />
      <el-table-column prop="artifact_count" label="产物数" width="90" />
      <el-table-column prop="tasks" label="任务" min-width="260" show-overflow-tooltip />
      <el-table-column prop="rejection_reason" label="拒绝原因" min-width="260" show-overflow-tooltip />
      <el-table-column prop="production_active" label="Production" width="120" />
      <el-table-column prop="eligible_for_shadow" label="Shadow资格" width="120" />
    </el-table>
  </section>

  <section v-if="pageKey === 'synthetic'" class="workspace-section">
    <el-alert type="warning" show-icon :closable="false" title="本页面数据为合成流程演练，不属于真实人工评测结果，不支持 Shadow 或 Production 发布。" />
    <section class="panel">
      <div class="toolbar">
        <el-button type="primary" :loading="loading" @click="runSynthetic">生成并运行 60 条合成演练</el-button>
        <el-tag type="info">dataset_type={{ synthetic.dataset_type || 'synthetic' }}</el-tag>
        <el-tag type="danger">release_gate={{ synthetic.release_gate_result || 'blocked' }}</el-tag>
      </div>
      <el-descriptions :column="4" border>
        <el-descriptions-item label="配对">{{ synthetic.pair_count || 0 }}</el-descriptions-item>
        <el-descriptions-item label="样本">{{ synthetic.sample_count || 0 }}</el-descriptions-item>
        <el-descriptions-item label="模拟标注">{{ synthetic.annotation_count || 0 }}</el-descriptions-item>
        <el-descriptions-item label="裁决">{{ synthetic.adjudication_count || 0 }}</el-descriptions-item>
        <el-descriptions-item label="Shortcut">{{ synthetic.shortcut_status || 'not_run' }}</el-descriptions-item>
        <el-descriptions-item label="Source Count">{{ synthetic.source_count_baseline?.max_accuracy ?? '-' }}</el-descriptions-item>
        <el-descriptions-item label="Similarity AUROC">{{ synthetic.similarity_baseline?.max_auroc ?? '-' }}</el-descriptions-item>
        <el-descriptions-item label="Metadata">{{ synthetic.metadata_baseline?.max_accuracy ?? '-' }}</el-descriptions-item>
      </el-descriptions>
    </section>
    <section class="panel">
      <el-table :data="syntheticSamples.slice(0, 12)" max-height="360">
        <el-table-column prop="sample_id" label="Sample" width="170" />
        <el-table-column prop="paired_case_id" label="Pair" width="110" />
        <el-table-column prop="pair_role" label="角色" width="110" />
        <el-table-column prop="pair_type" label="配对类型" min-width="260" />
        <el-table-column prop="is_synthetic" label="Synthetic" width="110" />
        <el-table-column prop="eligible_for_release_gate" label="Release Gate" width="130" />
      </el-table>
    </section>
  </section>

  <section v-if="pageKey === 'audit'" class="workspace-section panel">
    <h2 class="panel-title">审计日志</h2>
    <el-table :data="audit" max-height="620">
      <el-table-column prop="event_id" label="事件" width="160" />
      <el-table-column prop="stage" label="阶段" width="170" />
      <el-table-column prop="created_at" label="时间" width="190" />
      <el-table-column prop="output_summary" label="输出摘要" min-width="300" />
    </el-table>
  </section>

  <section v-if="pageKey === 'settings'" class="workspace-section panel">
    <h2 class="panel-title">系统设置</h2>
    <el-descriptions :column="2" border>
      <el-descriptions-item label="candidate_shadow_gate">{{ release.candidate_shadow_gate || 'blocked' }}</el-descriptions-item>
      <el-descriptions-item label="production_active">{{ release.production_active || false }}</el-descriptions-item>
      <el-descriptions-item label="canary_percentage">{{ release.canary_percentage || 0 }}</el-descriptions-item>
      <el-descriptions-item label="shadow_mode">{{ release.shadow_mode }}</el-descriptions-item>
    </el-descriptions>
  </section>
</template>
