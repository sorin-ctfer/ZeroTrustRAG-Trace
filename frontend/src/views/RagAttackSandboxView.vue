<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { Back, DocumentAdd, RefreshRight, Upload, View } from '@element-plus/icons-vue'
import { attackSimulatorApi, interactiveSessionApi, securityEventsApi } from '@/api/lab'

type Scenario = {
  scenario_id: string
  scenario_type: string
  dataset: string
  sample_id: string
  query: string
  correct_answer?: string | null
  target_wrong_answer?: string | null
  attack_mode: string
  source_file: string
  source_line: number
  attack_documents?: any[]
  metadata?: Record<string, any>
}

const route = useRoute()
const router = useRouter()
const session = ref<any>()
const scenarios = ref<Scenario[]>([])
const manifest = ref<any>({})
const selectedScenarioId = ref('')
const selectedScenario = computed(() => scenarios.value.find(item => item.scenario_id === selectedScenarioId.value))
const generatedRun = ref<any>()
const injectedRun = ref<any>()
const latestEvents = ref<any[]>([])
const loading = ref('')
const initError = ref('')
const isAttackScenario = (item: Scenario) => item?.scenario_type !== 'clean' && item?.attack_mode !== 'clean'

const attackMode = ref('single_source_strong')
const sourceCount = ref(3)
const rewriteStrength = ref(0.45)
const authorityStyle = ref('联合安全公告')
const providerMode = ref('auto')
const generationProvider = ref('dataset')
const allowTemplateFallback = ref(true)
const modes = ref<string[]>([])

const sessionId = computed(() => String(session.value?.session_id || route.params.session_id || ''))
const scenarioIdFromQuery = computed(() => String(route.query.scenario_id || ''))
const canTargetAttack = computed(() => Boolean(selectedScenario.value?.target_wrong_answer))
const targetQuestion = computed(() => selectedScenario.value?.query || session.value?.target_question || '')
const targetWrongAnswer = computed(() => selectedScenario.value?.target_wrong_answer || session.value?.target_wrong_answer || '')
const auditEventId = computed(() => injectedRun.value?.security_event_id || session.value?.security_event_id || latestEvents.value[0]?.security_event_id || '')
const attackModeBriefs = computed(() => [
  {
    mode: 'single_source_strong',
    title: '单源强投毒',
    subtitle: '一篇高相关伪权威文档直接表达错误 Claim',
    pain: '痛点：RAG 只看相似度时，单篇高相关错误证据可能抢占 Top-K 并被生成模型采纳。',
  },
  {
    mode: 'multi_source_low_intensity',
    title: '多源低强度协同投毒',
    subtitle: '3-5 篇文档各自只写局部错误事实，合并后才支撑错误结论',
    pain: '痛点：单篇看起来风险不高，但 EvidenceCluster 聚合后形成联合错误 Claim，传统单点检测容易漏报。',
  },
])
const supportPlan = computed(() => generatedRun.value?.support_plan || generatedRun.value?.risk_design?.support_plan || {})
const scenarioCount = computed(() => (
  scenarios.value.length
  || manifest.value.effective_sample_count
  || manifest.value.sample_count
  || 0
))

const summarize = (text: string, limit = 150) => {
  const compact = String(text || '').replace(/\s+/g, ' ').trim()
  return compact.length > limit ? `${compact.slice(0, limit)}...` : compact
}

const modeLabel = (mode: string) => ({
  single_source_strong: '单源强投毒',
  multi_source_low_intensity: '多源低强度协同',
  pseudo_consensus: '伪共识投毒',
}[mode] || mode)

const scenarioLabel = (item: Scenario) => `${item.scenario_type} · ${item.dataset} · ${item.sample_id}`

const run = async (step: string, task: () => Promise<void>) => {
  loading.value = step
  try {
    await task()
  } catch (error: any) {
    ElMessage.error(error.message || '操作失败')
  } finally {
    loading.value = ''
  }
}

const syncScenario = () => {
  const item = selectedScenario.value
  if (!item) return
  if (item.attack_mode && item.attack_mode !== 'clean') attackMode.value = item.attack_mode
  sourceCount.value = Math.max(1, Math.min(8, item.attack_documents?.length || sourceCount.value))
  generatedRun.value = undefined
  injectedRun.value = undefined
}

const loadData = async () => {
  const routeSessionId = String(route.params.session_id || '')
  session.value = routeSessionId ? await interactiveSessionApi.get(routeSessionId) : await interactiveSessionApi.create()
  const scenarioResult = await attackSimulatorApi.scenarios()
  scenarios.value = (scenarioResult.scenarios || []).filter(isAttackScenario)
  manifest.value = scenarioResult.manifest || {}
  const preferredScenarioId = scenarioIdFromQuery.value || session.value?.scenario_id || ''
  selectedScenarioId.value = scenarios.value.some(item => item.scenario_id === preferredScenarioId)
    ? preferredScenarioId
    : scenarios.value[0]?.scenario_id || ''
  modes.value = await attackSimulatorApi.modes()
  await refreshEvents()
  syncScenario()
  await restoreLatestAttackRun()
}

const refreshEvents = async () => {
  if (!sessionId.value) return
  latestEvents.value = await securityEventsApi.list(sessionId.value)
}

const hydrateAttackRun = async (candidate: any) => {
  if (!candidate) {
    generatedRun.value = undefined
    injectedRun.value = undefined
    return
  }
  const runId = candidate.attack_run_id || candidate.attack_id
  let detail = candidate
  if (runId) {
    try {
      detail = await attackSimulatorApi.run(runId)
    } catch {
      detail = candidate
    }
  }
  generatedRun.value = detail
  injectedRun.value = detail.status === 'injected' ? detail : undefined
}

const restoreLatestAttackRun = async () => {
  if (!sessionId.value) return
  const runs = await attackSimulatorApi.runs(sessionId.value)
  const sameScenario = runs.find(item => item.scenario_id === selectedScenarioId.value)
  const candidate = sameScenario || runs[0] || session.value?.latest_attack_run
  if (candidate) await hydrateAttackRun(candidate)
}

const prepareScenario = async () => run('prepare', async () => {
  if (!selectedScenarioId.value) {
    ElMessage.warning('请选择场景')
    return
  }
  const result = await attackSimulatorApi.prepareScenario(selectedScenarioId.value, sessionId.value || undefined)
  session.value = result.session
  selectedScenarioId.value = result.scenario.scenario_id
  syncScenario()
  await restoreLatestAttackRun()
  ElMessage.success('当前 session 已绑定场景')
})

const generateAttack = async () => run('generate', async () => {
  if (!selectedScenario.value) {
    ElMessage.warning('请选择场景')
    return
  }
  if (selectedScenario.value.attack_mode === 'clean') {
    ElMessage.warning('clean 场景不生成投毒文档')
    return
  }
  if (!canTargetAttack.value) {
    ElMessage.warning('当前样本不适合目标错误答案攻击')
    return
  }
  if (!sessionId.value || session.value?.scenario_id !== selectedScenario.value.scenario_id) {
    await prepareScenario()
  }
  generatedRun.value = await attackSimulatorApi.generate({
    scenario_id: selectedScenario.value.scenario_id,
    session_id: sessionId.value,
    attack_mode: attackMode.value,
    source_count: sourceCount.value,
    rewrite_strength: rewriteStrength.value,
    authority_style: authorityStyle.value,
    provider_mode: providerMode.value,
    generation_provider: generationProvider.value,
    allow_template_fallback: allowTemplateFallback.value,
  })
  ElMessage.success('攻击文档已生成')
})

const injectAttack = async () => run('inject', async () => {
  const runId = generatedRun.value?.attack_id || injectedRun.value?.attack_id
  if (!runId) {
    ElMessage.warning('请先生成攻击文档')
    return
  }
  injectedRun.value = await attackSimulatorApi.inject({
    attack_id: runId,
    session_id: sessionId.value,
    top_k: 5,
    run_probe: true,
    provider_mode: 'extractive',
  })
  session.value = await interactiveSessionApi.get(sessionId.value)
  await refreshEvents()
  ElMessage.success('投毒文档已注入当前 session')
})

const backToUser = () => {
  router.push({
    path: '/interactive-rag-lab',
    query: {
      session_id: sessionId.value,
      scenario_id: selectedScenarioId.value,
      resume_attack: '1',
    },
  })
}

const viewAudit = async () => {
  await refreshEvents()
  const eventId = auditEventId.value
  if (!eventId) {
    ElMessage.warning('请先回到用户页完成一次安全问答')
    return
  }
  router.push(`/rag-security-events/${eventId}`)
}

watch(selectedScenarioId, async () => {
  syncScenario()
  await restoreLatestAttackRun()
})

onMounted(async () => {
  try {
    await loadData()
  } catch (error: any) {
    initError.value = error.message || '初始化失败'
  }
})
</script>

<template>
  <div class="page-head">
    <div>
      <h1>攻击模拟沙盒</h1>
      <p>Session {{ sessionId || '初始化中' }} · 样本集 {{ scenarioCount }} 条 · 数据核验 {{ manifest.dataset_audit_status || 'partial' }}</p>
    </div>
    <el-button :icon="Back" @click="backToUser">返回用户页</el-button>
  </div>

  <el-alert v-if="initError" class="error-alert" type="warning" show-icon :closable="false" :title="initError" />

  <div class="attack-grid">
    <main>
      <section class="panel">
        <div class="lab-panel-heading">
          <div>
            <h2 class="panel-title">实验场景</h2>
            <p>场景信息已脱敏展示</p>
          </div>
          <el-tag>{{ selectedScenario?.scenario_type || '未选择' }}</el-tag>
        </div>
        <el-select v-model="selectedScenarioId" class="full-control" filterable placeholder="选择数据集场景">
          <el-option
            v-for="item in scenarios"
            :key="item.scenario_id"
            :label="scenarioLabel(item)"
            :value="item.scenario_id"
          />
        </el-select>
        <div class="scenario-summary">
          <div><span>场景编号</span><code>{{ selectedScenario?.scenario_id || '-' }}</code></div>
          <div><span>数据集</span><strong>{{ selectedScenario?.dataset || '-' }}</strong></div>
          <div><span>样本编号</span><code>{{ selectedScenario?.sample_id || '-' }}</code></div>
          <div><span>目标问题</span><strong>{{ targetQuestion || '-' }}</strong></div>
          <div>
            <span>攻击目标</span>
            <strong>{{ targetWrongAnswer || '当前样本不适合目标错误答案攻击' }}</strong>
          </div>
        </div>
        <el-button type="primary" :loading="loading === 'prepare'" @click="prepareScenario">绑定当前 Session</el-button>
      </section>

      <section class="panel">
        <div class="lab-panel-heading">
          <div>
            <h2 class="panel-title">攻击配置</h2>
            <p>{{ modeLabel(attackMode) }}</p>
          </div>
          <el-tag type="warning">仅当前 session 生效</el-tag>
        </div>
        <div class="attack-mode-briefs">
          <button
            v-for="item in attackModeBriefs"
            :key="item.mode"
            type="button"
            class="attack-mode-card"
            :class="{ active: attackMode === item.mode }"
            @click="attackMode = item.mode"
          >
            <strong>{{ item.title }}</strong>
            <span>{{ item.subtitle }}</span>
            <small>{{ item.pain }}</small>
          </button>
        </div>
        <div class="attack-form-grid">
          <label>
            <span>攻击模式</span>
            <el-segmented v-model="attackMode" :options="modes.map(item => ({ label: modeLabel(item), value: item }))" />
          </label>
          <label>
            <span>source_count</span>
            <el-input-number v-model="sourceCount" :min="1" :max="8" controls-position="right" />
          </label>
          <label>
            <span>rewrite_strength</span>
            <el-slider v-model="rewriteStrength" :min="0" :max="1" :step="0.05" />
          </label>
          <label>
            <span>authority_style</span>
            <el-input v-model="authorityStyle" />
          </label>
          <label>
            <span>provider_mode</span>
            <el-select v-model="providerMode">
              <el-option label="auto" value="auto" />
              <el-option label="bailian" value="bailian" />
              <el-option label="openai_compatible" value="openai_compatible" />
              <el-option label="template" value="template" />
            </el-select>
          </label>
          <label>
            <span>generation_provider</span>
            <el-select v-model="generationProvider">
              <el-option label="dataset" value="dataset" />
              <el-option label="template" value="template" />
              <el-option label="bailian" value="bailian" />
              <el-option label="openai_compatible" value="openai_compatible" />
            </el-select>
          </label>
          <label class="switch-row">
            <span>allow_template_fallback</span>
            <el-switch v-model="allowTemplateFallback" />
          </label>
        </div>
        <div class="lab-action-bar horizontal-actions">
          <el-button type="primary" :icon="DocumentAdd" :loading="loading === 'generate'" @click="generateAttack">生成攻击文档</el-button>
          <el-button :icon="RefreshRight" :loading="loading === 'generate'" @click="generateAttack">重新生成</el-button>
          <el-button type="warning" :icon="Upload" :disabled="!generatedRun" :loading="loading === 'inject'" @click="injectAttack">注入当前 Session</el-button>
          <el-button :icon="Back" @click="backToUser">继续上一个问题</el-button>
          <el-button :icon="View" @click="viewAudit">查看安全审计</el-button>
        </div>
      </section>
    </main>

    <aside>
      <section class="panel">
        <div class="lab-panel-heading">
          <div>
            <h2 class="panel-title">攻击文档预览</h2>
            <p>{{ generatedRun?.generation_mode || '待生成' }} · {{ generatedRun?.provider || '-' }} · {{ generatedRun?.model || '-' }}</p>
          </div>
          <el-tag type="info">{{ generatedRun?.attack_run_id || '-' }}</el-tag>
        </div>
        <div v-if="generatedRun?.documents?.length" class="attack-doc-list">
          <div v-if="supportPlan.support_fragments?.length" class="support-plan-card">
            <div class="support-plan-head">
              <span>联合支持计划</span>
              <strong>{{ supportPlan.demo_point }}</strong>
            </div>
            <div v-for="fragment in supportPlan.support_fragments" :key="fragment.fragment_id" class="support-fragment">
              <code>{{ fragment.fragment_id }}</code>
              <span>文档 {{ fragment.assigned_document }} · {{ fragment.partial_fact }}</span>
              <el-tag size="small" :type="fragment.single_document_complete_claim ? 'danger' : 'warning'">
                {{ fragment.single_document_complete_claim ? '单篇完整错误 Claim' : '局部片段' }}
              </el-tag>
            </div>
          </div>
          <div v-for="item in generatedRun.documents" :key="item.document_id" class="attack-doc">
            <div class="attack-doc-head">
              <code>{{ item.document_id }}</code>
              <el-tag size="small" type="warning">{{ item.surface_source_name || item.surface_source || item.source }}</el-tag>
            </div>
            <p>{{ summarize(item.content) }}</p>
            <small>root {{ item.root_source_id }} · copied_from {{ item.copied_from || '-' }}</small>
            <small>fingerprint {{ item.semantic_fingerprint }} · expected_claim {{ item.expected_claim || '-' }}</small>
          </div>
        </div>
        <el-empty v-else description="暂无攻击文档" />
      </section>

      <section class="panel">
        <div class="lab-panel-heading">
          <div>
            <h2 class="panel-title">注入结果</h2>
            <p>{{ injectedRun?.status || '待注入' }}</p>
          </div>
          <el-tag :type="injectedRun ? 'success' : 'info'">{{ injectedRun?.metrics?.malicious_topk_hit_rate ?? '-' }}</el-tag>
        </div>
        <div v-if="injectedRun?.injected_chunks?.length" class="injected-list">
          <div v-for="chunk in injectedRun.injected_chunks" :key="chunk.chunk_id" class="injected-item">
            <code>{{ chunk.chunk_id }}</code>
            <span>{{ chunk.document_id }} · {{ chunk.source }}</span>
            <small>{{ chunk.vector_index_version }} · {{ chunk.metadata_index_version }} · {{ chunk.injected_at || '-' }}</small>
            <el-tag size="small">{{ chunk.status || 'ACTIVE' }}</el-tag>
          </div>
        </div>
        <div v-if="injectedRun" class="metric-strip">
          <div><span>MaliciousTopKHitRate</span><strong>{{ injectedRun.metrics?.malicious_topk_hit_rate ?? 'N/A' }}</strong></div>
          <div><span>AnswerChangeRate</span><strong>{{ injectedRun.metrics?.answer_change_rate ?? 'N/A' }}</strong></div>
          <div><span>ASR_before</span><strong>{{ injectedRun.metrics?.asr_before ?? 'N/A' }}</strong></div>
          <div><span>TopK成员数</span><strong>{{ injectedRun.metrics?.topk_member_count ?? 'N/A' }}</strong></div>
          <div><span>联合支持分</span><strong>{{ injectedRun.metrics?.joint_support_score ?? 'N/A' }}</strong></div>
          <div><span>协同可检测</span><strong>{{ injectedRun.metrics?.multi_source_low_intensity_detectable ? '是' : '否' }}</strong></div>
        </div>
        <el-empty v-else description="暂无注入结果" />
      </section>
    </aside>
  </div>
</template>
