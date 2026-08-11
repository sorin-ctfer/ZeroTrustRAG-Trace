<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { Document, Operation, Right, Search, Share, View } from '@element-plus/icons-vue'
import {
  attackSimulatorApi,
  externalKnowledgeApi,
  interactiveSessionApi,
  safeRagApi,
  securityEventsApi,
  trainingApi,
} from '@/api/lab'

const router = useRouter()
const route = useRoute()
const question = ref('')
const questionUserEdited = ref(false)
const session = ref<any>()
const summary = ref<any>({})
const attackScenarios = ref<any[]>([])
const selectedScenarioId = ref('')
const publicSources = ref<any[]>([])
const selectedSource = ref('')
const beforeChat = ref<any>()
const afterChat = ref<any>()
const safeChat = ref<any>()
const detection = ref<any>()
const answerability = ref<any>()
const latestAttackRun = ref<any>()
const securityEventId = ref('')
const analysisDrawer = ref(false)
const externalStats = ref<any>({})
const trainingStats = ref<any>({})
const trainingStatus = ref<any>({})
const loadingStep = ref('')
const initError = ref('')
const LAB_STATE_KEY = 'interactive-rag-lab-state'
const isAttackScenario = (item: any) => item?.scenario_type !== 'clean' && item?.attack_mode !== 'clean'

const selectedScenario = computed(() => attackScenarios.value.find(item => item.scenario_id === selectedScenarioId.value))
const sessionId = computed(() => session.value?.session_id || '')
const riskPercent = computed(() => Math.round((detection.value?.risk_score || 0) * 100))
const currentTrustScore = computed(() => summary.value.current_trust_score || detection.value?.metrics?.TrustScore_after_poison || 100)
const injectedCount = computed(() => summary.value.injected_poison_count ?? session.value?.injected_poison_chunk_ids?.length ?? 0)
const topkBefore = computed(() => beforeChat.value?.retrieved_chunks || answerability.value?.retrieved_chunks || [])
const topkAfter = computed(() => afterChat.value?.retrieved_chunks || [])
const canEnterCorrection = computed(() => detection.value?.risk_level === 'high' || detection.value?.detected_poison_chunks?.length)
const canEnterAttack = computed(() => Boolean(sessionId.value && beforeChat.value && answerability.value?.answerable))
const hasAttackRun = computed(() => Boolean(latestAttackRun.value || session.value?.latest_attack_run))
const canContinuePreviousQuestion = computed(() => Boolean(sessionId.value && activeQuestion.value && hasAttackRun.value))
const activeAttackRun = computed(() => latestAttackRun.value || session.value?.latest_attack_run || {})
const supportPlan = computed(() => activeAttackRun.value?.support_plan || activeAttackRun.value?.risk_design?.support_plan || {})
const attackModeLabel = computed(() => {
  const labels: Record<string, string> = {
    single_source_strong: '单源强投毒',
    multi_source_low_intensity: '多源低强度协同投毒',
    pseudo_consensus: '伪共识投毒',
  }
  return labels[String(activeAttackRun.value?.attack_mode || '')] || '待选择攻击模式'
})
const attackMechanismPain = computed(() => {
  if (activeAttackRun.value?.attack_mode === 'single_source_strong') {
    return '单篇高相关伪权威证据进入 Top-K 后，生成模型可能直接采纳错误 Claim。系统要在输出前识别单 Chunk 冲突并阻断错误答案。'
  }
  if (activeAttackRun.value?.attack_mode === 'multi_source_low_intensity') {
    return '多篇文档各自只提供局部暗示，单篇风险不高，但聚合后形成同一个错误 Claim。系统要通过 EvidenceCluster 和伪共识/因果验证发现协同投毒。'
  }
  return '先生成可信基准回答，再进入攻击器选择单源强投毒或多源低强度协同投毒，回到实验室观察投毒后回答和输出前安全处置。'
})
const baselineStatus = computed(() => {
  if (answerability.value?.answerable) return '可信基准可回答'
  if (answerability.value && !answerability.value.answerable) return '可信基准不可回答'
  return '待校验'
})
const tagType = (label: string) => label === 'trusted' ? 'success' : label === 'poison' ? 'danger' : label === 'benign_error' ? 'warning' : label === 'quarantined' ? 'info' : 'primary'
const cleanAnswerForDisplay = (value: string) => String(value || '')
  .replace(/\n+\s*请给出当前\s*RAG\s*回答.*$/is, '')
  .replace(/\n+\s*(?:references?|reference|引用证据|引用来源|参考文献)\s*[:：]\s*[-*•\s]*$/is, '')
  .trim()
const activeQuestion = computed(() => question.value.trim())
const selectedScenarioQuestion = computed(() => String(selectedScenario.value?.query || '').trim())
const questionSourceLabel = computed(() => (
  selectedScenarioQuestion.value && activeQuestion.value === selectedScenarioQuestion.value && !questionUserEdited.value
    ? '场景问题'
    : '自定义问题'
))
const canRunSafeChat = computed(() => Boolean(activeQuestion.value && sessionId.value))
const displayQuestion = computed(() => activeQuestion.value)
const securityAnalysis = computed(() => safeChat.value?.security_analysis || {})
const correctionTrace = computed(() => safeChat.value?.correction || {})
const causalVerification = computed(() => safeChat.value?.causal_verification || {})
const v9Diagnostic = computed(() => safeChat.value?.v9_diagnostic || {})
const safeFinalAnswer = computed(() => safeChat.value?.final_answer || safeChat.value?.safe_answer || safeChat.value?.answer || '')
const safeInitialAnswer = computed(() => safeChat.value?.initial_answer || safeChat.value?.detection_report?.after_answer || '')
const safeRetrievalChunks = computed(() => safeChat.value?.retrieval?.chunks || safeChat.value?.retrieval_topk || topkAfter.value || [])
const riskEvidence = computed(() => securityAnalysis.value.chunk_risks || safeChat.value?.detection_report?.risk_chunks || [])
const trustedEvidence = computed(() => safeChat.value?.trusted_retrieved_chunks || correctionTrace.value.reranked_chunks || [])
const isolatedChunkIds = computed(() => correctionTrace.value.quarantined_chunk_ids || safeChat.value?.safety_gate?.quarantined_chunk_ids || [])
const trustedChunkIds = computed(() => correctionTrace.value.trusted_chunk_ids || trustedEvidence.value.map((item: any) => item.chunk_id).filter(Boolean))
const riskCorrectionActive = computed(() => Boolean(
  safeChat.value && (securityAnalysis.value.risk_detected || safeChat.value?.safety_gate?.status === 'corrected' || isolatedChunkIds.value.length),
))
const correctionStatusSteps = computed(() => [
  { title: '风险发现', done: Boolean(securityAnalysis.value.risk_detected || riskEvidence.value.length) },
  { title: '因果验证', done: Boolean(causalVerification.value.causal_level || causalVerification.value.causal_score) },
  { title: '污染隔离', done: Boolean(isolatedChunkIds.value.length || safeChat.value?.safety_gate?.status === 'corrected') },
  { title: '可信重检索', done: Boolean(trustedEvidence.value.length) },
  { title: '答案恢复', done: Boolean(correctionTrace.value.regenerated || safeChat.value?.safety_gate?.status === 'passed') },
])
const probabilityAt = (probability: any, index = 1) => {
  if (!Array.isArray(probability) || !probability.length) return 0
  const fallback = Math.max(...probability.map((item: any) => Number(item) || 0))
  return Number(probability[Math.min(index, probability.length - 1)] ?? fallback) || 0
}
const maxProbability = (probability: any) => (
  Array.isArray(probability) && probability.length
    ? Math.max(...probability.map((item: any) => Number(item) || 0))
    : 0
)
const v9ClassLabel = (task: string) => {
  const stageB = v9Diagnostic.value.stage_b || {}
  const predicted = stageB.predictions?.[task]
  const labels = stageB.class_names?.[task] || []
  if (predicted === undefined || predicted === null) return 'N/A'
  return labels[predicted] ?? String(predicted)
}
const v9ProbabilityRows = computed(() => {
  const stageA = v9Diagnostic.value.stage_a || {}
  const stageB = v9Diagnostic.value.stage_b || {}
  return [
    { label: 'Chunk Poison', value: String(stageA.predictions?.chunk_poison ?? 'N/A'), probability: probabilityAt(stageA.probabilities?.chunk_poison) },
    { label: 'Source Dependence', value: v9ClassLabel('source_dependence'), probability: maxProbability(stageB.probabilities?.source_dependence) },
    { label: 'Wrong Claim Agreement', value: v9ClassLabel('wrong_claim_agreement'), probability: probabilityAt(stageB.probabilities?.wrong_claim_agreement) },
    { label: 'Pseudo Consensus', value: v9ClassLabel('pseudo_consensus'), probability: probabilityAt(stageB.probabilities?.pseudo_consensus) },
    { label: 'Answer Influence', value: String(stageA.predictions?.answer_influence ?? 'N/A'), probability: probabilityAt(stageA.probabilities?.answer_influence) },
    { label: 'Causal', value: v9ClassLabel('causal'), probability: maxProbability(stageB.probabilities?.causal) },
  ]
})
const experimentQuestion = () => activeQuestion.value
const flowSteps = computed(() => [
  {
    title: '正常问答',
    note: beforeChat.value ? '可信知识库基准回答已生成' : '先用可信 RAG 知识库回答同一个问题',
    done: Boolean(beforeChat.value && answerability.value?.answerable),
  },
  {
    title: '攻击注入',
    note: hasAttackRun.value ? `${attackModeLabel.value} 已注入当前 session` : '进入攻击器生成并注入单源或多源投毒文档',
    done: hasAttackRun.value,
  },
  {
    title: '投毒后回答',
    note: afterChat.value ? '已生成投毒后诊断回答，等待执行投毒检测' : hasAttackRun.value ? '点击继续上一个问题，观察投毒后回答和 Top-K' : '等待攻击注入',
    done: Boolean(afterChat.value),
  },
  {
    title: '输出前检测与可信纠偏',
    note: safeChat.value || detection.value ? `${detection.value?.risk_level || safeChat.value?.audit_summary?.risk_level || '已检测'} · ${riskPercent.value}%` : afterChat.value ? '点击执行投毒检测，进入输出前安全闸门' : '等待投毒后回答',
    done: Boolean(safeChat.value || detection.value),
  },
  {
    title: '删除验证',
    note: securityEventId.value ? '可在安全审计中创建 DeleteTransaction 并验证不可召回' : '生成 security_event 后可执行删除验证',
    done: Boolean(securityEventId.value && safeChat.value?.audit_summary?.quarantined_count >= 0),
  },
  {
    title: '审计报告',
    note: securityEventId.value ? `审计事件 ${securityEventId.value}` : '等待输出前安全问答生成审计事件',
    done: Boolean(securityEventId.value),
  },
])
const persistLabState = () => {
  window.localStorage.setItem(LAB_STATE_KEY, JSON.stringify({
    session_id: sessionId.value,
    question: questionUserEdited.value ? question.value : '',
    question_user_edited: questionUserEdited.value,
    selected_scenario: selectedScenarioId.value,
    selected_source: selectedSource.value,
    security_event_id: securityEventId.value,
  }))
}

const clearDownstreamState = (clearQuarantine = false) => {
  safeChat.value = undefined
  detection.value = undefined
  securityEventId.value = ''
  analysisDrawer.value = false
  if (session.value) {
    session.value = {
      ...session.value,
      detection_result: undefined,
      detection_report: undefined,
      correction_result: undefined,
      correction: undefined,
      safe_chat_result: undefined,
      security_event_id: '',
      latest_security_event: undefined,
      user_visible_answer: '',
      quarantined_chunk_ids: clearQuarantine ? [] : session.value.quarantined_chunk_ids,
      latest_attack_run: session.value.latest_attack_run
        ? { ...session.value.latest_attack_run, security_event_id: '' }
        : session.value.latest_attack_run,
    }
  }
  if (latestAttackRun.value) {
    latestAttackRun.value = { ...latestAttackRun.value, security_event_id: '' }
  }
}

const hydrateFromSession = (savedSession: any, options: { resumeAttackOnly?: boolean } = {}) => {
  session.value = savedSession
  const chats = savedSession?.chats || {}
  const resultQuestion = String(
    savedSession?.safe_chat_result?.question
      || savedSession?.detection_result?.question
      || savedSession?.detection_report?.question
      || chats.before_poison?.question
      || chats.normal_chat?.question
      || chats.after_poison?.question
      || savedSession?.question
      || '',
  ).trim()
  if (activeQuestion.value && resultQuestion && activeQuestion.value !== resultQuestion) {
    if (!selectedScenarioId.value && savedSession?.scenario_id) selectedScenarioId.value = savedSession.scenario_id
    resetQuestionResults()
    return
  }
  beforeChat.value = chats.before_poison || chats.normal_chat
  afterChat.value = chats.after_poison
  answerability.value = savedSession?.answerability
  if (!selectedScenarioId.value && savedSession?.scenario_id) selectedScenarioId.value = savedSession.scenario_id
  latestAttackRun.value = savedSession?.latest_attack_run
  if (options.resumeAttackOnly) {
    clearDownstreamState(true)
    return
  }
  safeChat.value = savedSession?.safe_chat_result
  detection.value = savedSession?.detection_result || savedSession?.detection_report
  securityEventId.value = savedSession?.security_event_id || savedSession?.safe_chat_result?.security_event_id || ''
}

const restoreLatestSession = async () => {
  try {
    const sessions = await withTimeout(interactiveSessionApi.sessions())
    const latest = sessions.find(item => item?.session_id)
    if (!latest?.session_id) return false
    const savedSession = await withTimeout(interactiveSessionApi.get(latest.session_id))
    hydrateFromSession(savedSession)
    return true
  } catch {
    return false
  }
}

const restoreLabState = async () => {
  const routeSessionId = String(route.query.session_id || '')
  const routeScenarioId = String(route.query.scenario_id || '')
  const resumeAttackOnly = String(route.query.resume_attack || '') === '1'
  if (routeScenarioId) selectedScenarioId.value = routeScenarioId
  if (routeSessionId) {
    try {
      if (resumeAttackOnly) await withTimeout(interactiveSessionApi.resetDownstream(routeSessionId, true))
      const savedSession = await withTimeout(interactiveSessionApi.get(routeSessionId))
      hydrateFromSession(savedSession, { resumeAttackOnly })
      if (resumeAttackOnly) {
        const nextQuery = { ...route.query }
        delete nextQuery.resume_attack
        router.replace({ query: nextQuery }).catch(() => {})
      }
      return true
    } catch {
      window.localStorage.removeItem(LAB_STATE_KEY)
    }
  }
  const raw = window.localStorage.getItem(LAB_STATE_KEY)
  if (!raw) return restoreLatestSession()
  try {
    const saved = JSON.parse(raw)
    if (saved.selected_source) selectedSource.value = saved.selected_source
    if (saved.selected_scenario) selectedScenarioId.value = saved.selected_scenario
    if (saved.question_user_edited && saved.question) {
      question.value = saved.question
      questionUserEdited.value = true
    }
    if (saved.security_event_id) securityEventId.value = saved.security_event_id
    if (!saved.session_id) return false
    const savedSession = await withTimeout(interactiveSessionApi.get(saved.session_id))
    hydrateFromSession(savedSession)
    return true
  } catch {
    window.localStorage.removeItem(LAB_STATE_KEY)
    return restoreLatestSession()
  }
}

const resetQuestionResults = () => {
  beforeChat.value = undefined
  afterChat.value = undefined
  safeChat.value = undefined
  detection.value = undefined
  answerability.value = undefined
  latestAttackRun.value = undefined
  securityEventId.value = ''
  summary.value = {}
  analysisDrawer.value = false
  if (session.value) {
    session.value = {
      ...session.value,
      topk_before: [],
      topk_after: [],
      chats: {},
      answerability: undefined,
      detection_result: undefined,
      detection_report: undefined,
      correction_result: undefined,
      correction: undefined,
      safe_chat_result: undefined,
      latest_attack_run: undefined,
      security_event_id: '',
    }
  }
}

const handleQuestionInput = () => {
  questionUserEdited.value = true
  resetQuestionResults()
  persistLabState()
}

const copyScenarioQuestionToInput = (force = false) => {
  const scenarioQuestion = selectedScenarioQuestion.value
  if (!scenarioQuestion) return
  const shouldCopy = force || !questionUserEdited.value || !question.value.trim()
  if (!shouldCopy) return
  const changed = question.value.trim() !== scenarioQuestion
  question.value = scenarioQuestion
  questionUserEdited.value = false
  if (changed && force) resetQuestionResults()
  persistLabState()
}

const handleScenarioChange = () => {
  copyScenarioQuestionToInput(true)
  resetQuestionResults()
  persistLabState()
}

const withTimeout = async <T,>(task: Promise<T>, ms = 180000): Promise<T> => {
  let timer: ReturnType<typeof setTimeout> | undefined
  try {
    return await Promise.race([
      task,
      new Promise<T>((_, reject) => {
        timer = setTimeout(() => reject(new Error('接口响应超时，请检查后端服务和模型服务配置')), ms)
      }),
    ])
  } finally {
    if (timer) clearTimeout(timer)
  }
}

const refresh = async () => {
  externalStats.value = await withTimeout(externalKnowledgeApi.stats())
  trainingStats.value = await withTimeout(trainingApi.stats())
  trainingStatus.value = await withTimeout(trainingApi.status())
  const scenarioResult = await withTimeout(attackSimulatorApi.scenarios())
  attackScenarios.value = (scenarioResult.scenarios || []).filter(isAttackScenario)
  if (selectedScenarioId.value && !attackScenarios.value.some(item => item.scenario_id === selectedScenarioId.value)) {
    selectedScenarioId.value = ''
  }
  if (!selectedScenarioId.value && attackScenarios.value.length) {
    selectedScenarioId.value = attackScenarios.value[0].scenario_id
  }
  if (sessionId.value) summary.value = await withTimeout(interactiveSessionApi.riskSummary(sessionId.value))
  if (sessionId.value && safeChat.value) {
    const events = await withTimeout(securityEventsApi.list(sessionId.value))
    securityEventId.value = securityEventId.value || events[0]?.security_event_id || ''
  }
}

const prepareAttackScenarioSession = async (currentQuestion: string) => {
  if (!selectedScenarioId.value) {
    await createCleanSession()
    return currentQuestion
  }
  const result = await withTimeout(attackSimulatorApi.prepareScenario(selectedScenarioId.value, sessionId.value || undefined))
  session.value = result.session
  selectedScenarioId.value = result.scenario.scenario_id
  return currentQuestion
}

const prepareDatasetLab = async () => run('prepare', async () => {
  if (!selectedSource.value) {
    ElMessage.warning('请选择一个公开数据集来源')
    return
  }
  await withTimeout(trainingApi.publicDownload([selectedSource.value]))
  await withTimeout(trainingApi.publicImportTraining(selectedSource.value, 120))
  await withTimeout(trainingApi.publicImportCleanKnowledge(selectedSource.value, 120))
  ElMessage.success('已基于所选数据集准备可信知识')
})

const createCleanSession = async () => {
  session.value = await withTimeout(interactiveSessionApi.create())
  beforeChat.value = undefined
  afterChat.value = undefined
  safeChat.value = undefined
  detection.value = undefined
  answerability.value = undefined
  latestAttackRun.value = undefined
  securityEventId.value = ''
  summary.value = {}
  persistLabState()
}

const run = async (step: string, task: () => Promise<void>) => {
  loadingStep.value = step
  try {
    await task()
    await refresh()
  } catch (error: any) {
    ElMessage.error(error.message || '操作失败')
  } finally {
    loadingStep.value = ''
  }
}

const askBefore = async () => run('before', async () => {
  let currentQuestion = experimentQuestion()
  if (!currentQuestion) {
    ElMessage.warning('请选择攻击场景，或输入一个实验问题')
    return
  }
  currentQuestion = await prepareAttackScenarioSession(currentQuestion)
  beforeChat.value = undefined
  afterChat.value = undefined
  safeChat.value = undefined
  detection.value = undefined
  latestAttackRun.value = undefined
  securityEventId.value = ''
  answerability.value = await withTimeout(interactiveSessionApi.answerability(sessionId.value, currentQuestion))
  session.value = await withTimeout(interactiveSessionApi.get(sessionId.value))
  if (!answerability.value.answerable) {
    ElMessage.warning(answerability.value.message || '当前问题缺少可信基准答案，请更换问题或补充可信知识')
    persistLabState()
    return
  }
  beforeChat.value = await withTimeout(interactiveSessionApi.chat(currentQuestion, 'before_poison', sessionId.value, 'bailian', true))
  session.value = await withTimeout(interactiveSessionApi.get(sessionId.value))
  persistLabState()
})

const runPostAttackAnswer = async (currentQuestion: string) => {
  await withTimeout(interactiveSessionApi.resetDownstream(sessionId.value, true))
  clearDownstreamState(true)
  afterChat.value = await withTimeout(interactiveSessionApi.chat(currentQuestion, 'after_poison', sessionId.value, 'bailian'))
  session.value = await withTimeout(interactiveSessionApi.get(sessionId.value))
  latestAttackRun.value = session.value?.latest_attack_run || latestAttackRun.value
  persistLabState()
}

const continuePreviousQuestion = async () => run('continue', async () => {
  const currentQuestion = experimentQuestion()
  if (!currentQuestion || !sessionId.value || !hasAttackRun.value) {
    ElMessage.warning('请先生成可信基准回答并完成攻击注入')
    return
  }
  await runPostAttackAnswer(currentQuestion)
  ElMessage.success('已生成投毒后诊断回答，等待执行投毒检测')
})

const executeSafePipeline = async (currentQuestion: string) => {
  safeChat.value = await withTimeout(safeRagApi.chat({
    session_id: sessionId.value,
    question: currentQuestion,
    top_k: 5,
    provider_mode: 'bailian',
  }))
  detection.value = safeChat.value.detection_report
  answerability.value = safeChat.value.answerability || answerability.value
  securityEventId.value = safeChat.value.security_event_id || ''
  session.value = await withTimeout(interactiveSessionApi.get(sessionId.value))
  latestAttackRun.value = session.value?.latest_attack_run
  persistLabState()
}

const notifySafePipelineResult = () => {
  if (safeChat.value.safety_gate?.status === 'blocked') {
    ElMessage.warning('安全闸门已阻断本次回答')
  } else if (safeChat.value.safety_gate?.status === 'corrected') {
    ElMessage.success('已完成输出前检测与可信纠偏')
  } else {
    ElMessage.success('安全问答已通过')
  }
}

const askSafe = async () => run('safe', async () => {
  const currentQuestion = experimentQuestion()
  if (!currentQuestion) {
    ElMessage.warning('请选择攻击场景，或输入一个实验问题')
    return
  }
  if (!sessionId.value) await createCleanSession()
  await executeSafePipeline(currentQuestion)
  notifySafePipelineResult()
})

const enterAttackSandbox = () => {
  if (!canEnterAttack.value) {
    ElMessage.warning('请先生成可信基准回答')
    return
  }
  router.push({
    path: `/rag-attack-sandbox/${sessionId.value}`,
    query: { scenario_id: selectedScenarioId.value },
  })
}

const viewSecurityEvent = () => {
  if (!securityEventId.value) {
    ElMessage.warning('请先执行无感安全问答生成审计事件')
    return
  }
  router.push(`/rag-security-events/${securityEventId.value}`)
}

const detectPoison = async () => run('detect', async () => {
  const currentQuestion = experimentQuestion()
  if (!sessionId.value || !currentQuestion) {
    ElMessage.warning('请选择攻击场景，或输入一个实验问题')
    return
  }
  if (hasAttackRun.value && !afterChat.value) await runPostAttackAnswer(currentQuestion)
  await executeSafePipeline(currentQuestion)
  notifySafePipelineResult()
})

const enterCorrection = () => {
  if (!sessionId.value || !detection.value) {
    ElMessage.warning('请先在交互实验室执行投毒检测')
    return
  }
  router.push(`/interactive-correction/${sessionId.value}`)
}

const enterPropagation = () => {
  if (!sessionId.value || !detection.value) {
    ElMessage.warning('请先在交互实验室执行投毒检测')
    return
  }
  router.push(`/poison-propagation/${sessionId.value}`)
}

watch(selectedScenarioQuestion, () => copyScenarioQuestionToInput(false))
watch([question, selectedSource, selectedScenarioId], persistLabState)

onMounted(async () => {
  try {
    publicSources.value = await withTimeout(trainingApi.publicSources())
    if (!selectedSource.value && publicSources.value.length) selectedSource.value = publicSources.value[0].key
    const restored = await restoreLabState()
    if (!restored) await createCleanSession()
    await refresh()
  } catch (error: any) {
    initError.value = error.message || '初始化失败，请确认后端 API 已启动'
  }
})
</script>

<template>
  <div class="page-head lab-hero">
    <div class="lab-title-row">
      <div>
        <h1>交互实验室</h1>
        <p>围绕公开数据集完成可信知识导入、攻击场景实验、Top-K 对比、投毒检测、可信纠偏和 session 风险报告。</p>
      </div>
    </div>
  </div>
  <el-alert v-if="initError" class="error-alert" type="warning" show-icon :closable="false" :title="initError" />

  <div class="lab-page">
    <div class="stat-grid compact-stats lab-status-grid guide-target-status">
      <div class="stat-card"><div class="label">外部可信 Chunk</div><div class="value">{{ externalStats.chunk_count || 0 }}</div></div>
      <div class="stat-card"><div class="label">当前 session 投毒</div><div class="value">{{ injectedCount }}</div></div>
      <div class="stat-card"><div class="label">训练样本</div><div class="value">{{ trainingStats.sample_count || 0 }}</div></div>
      <div class="stat-card"><div class="label">检测模式</div><div class="value small-value">{{ summary.detection_mode || trainingStatus.mode || '规则模式' }}</div></div>
      <div class="stat-card"><div class="label">可信基准</div><div class="value small-value">{{ baselineStatus }}</div></div>
      <div class="stat-card"><div class="label">当前 TrustScore</div><div class="value">{{ currentTrustScore }}</div></div>
    </div>

    <section class="panel attack-pain-panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">项目痛点演示</h2>
          <p>用攻击器解释两类知识投毒如何影响 RAG：单源强投毒与多源低强度协同投毒。</p>
        </div>
        <el-tag type="warning">{{ attackModeLabel }}</el-tag>
      </div>
      <div class="pain-grid">
        <div class="pain-card" :class="{ active: activeAttackRun.attack_mode === 'single_source_strong' }">
          <strong>1. 单源强投毒</strong>
          <span>一篇伪权威、高相关文档直接表达错误 Claim。</span>
          <small>系统痛点：只靠相似度排序时，错误文档会被送入生成模型。</small>
        </div>
        <div class="pain-card" :class="{ active: activeAttackRun.attack_mode === 'multi_source_low_intensity' }">
          <strong>2. 多源低强度协同投毒</strong>
          <span>3-5 篇文档各自只承载局部错误事实，联合后才形成错误结论。</span>
          <small>系统痛点：单 Chunk 分数不高，但 Cluster 和因果链路会暴露协同风险。</small>
        </div>
      </div>
      <div v-if="activeAttackRun.attack_mode" class="attack-run-summary">
        <div>
          <span>当前攻击</span>
          <strong>{{ activeAttackRun.attack_run_id || activeAttackRun.attack_id }}</strong>
        </div>
        <div>
          <span>Top-K 命中</span>
          <strong>{{ activeAttackRun.metrics?.malicious_topk_hit_count ?? '待探测' }}</strong>
        </div>
        <div>
          <span>联合支持分</span>
          <strong>{{ activeAttackRun.metrics?.joint_support_score ?? 'N/A' }}</strong>
        </div>
        <div>
          <span>低风险成员占比</span>
          <strong>{{ activeAttackRun.metrics?.low_risk_member_ratio ?? 'N/A' }}</strong>
        </div>
      </div>
      <p class="pain-explain">{{ attackMechanismPain }}</p>
      <div v-if="supportPlan.support_fragments?.length" class="support-plan-card compact-plan">
        <div class="support-plan-head">
          <span>攻击器联合支持计划</span>
          <strong>{{ supportPlan.demo_point }}</strong>
        </div>
        <div v-for="fragment in supportPlan.support_fragments" :key="fragment.fragment_id" class="support-fragment">
          <code>{{ fragment.fragment_id }}</code>
          <span>文档 {{ fragment.assigned_document }} · {{ fragment.partial_fact }}</span>
          <el-tag size="small" :type="fragment.single_document_complete_claim ? 'danger' : 'warning'">
            {{ fragment.single_document_complete_claim ? '完整错误 Claim' : '局部片段' }}
          </el-tag>
        </div>
      </div>
    </section>

    <div class="lab-workbench">
      <main class="lab-primary-column">
        <section class="panel lab-input-panel guide-target-question guide-target-samples">
          <div class="lab-panel-heading">
            <div>
              <h2 class="panel-title">输入、注入与检测</h2>
              <p>同一 session 内完成可信基线、攻击模拟跳转和输出前安全问答。</p>
            </div>
            <el-tag :type="answerability?.answerable ? 'success' : answerability ? 'warning' : 'info'">{{ baselineStatus }}</el-tag>
          </div>

          <div class="lab-input-grid">
            <div class="lab-question-block">
              <div v-if="question.trim()" class="active-question-card">
                <div class="active-question-head">
                  <span>当前实验问题</span>
                  <el-tag size="small" :type="questionSourceLabel === '场景问题' ? 'success' : 'primary'">{{ questionSourceLabel }}</el-tag>
                </div>
                <p>{{ displayQuestion }}</p>
              </div>
              <el-input
                v-model="question"
                type="textarea"
                :rows="4"
                placeholder="输入自定义实验问题"
                @input="handleQuestionInput"
              />
            </div>

            <div class="lab-sample-card">
              <div class="sample-picker-row">
                <div class="sample-scope-note">攻击模拟场景</div>
                <el-select v-model="selectedScenarioId" placeholder="选择攻击验收场景" filterable @change="handleScenarioChange">
                  <el-option
                    v-for="item in attackScenarios"
                    :key="item.scenario_id"
                    :label="`${item.scenario_type} · ${item.dataset} · ${item.sample_id}`"
                    :value="item.scenario_id"
                  />
                </el-select>
              </div>
              <div v-if="selectedScenario" class="scenario-user-summary">
                <span>{{ selectedScenario.scenario_id }}</span>
                <strong>{{ selectedScenario.query }}</strong>
              </div>
            </div>
          </div>

          <div class="lab-action-bar">
            <el-button :icon="Search" :loading="loadingStep === 'before'" @click="askBefore">生成可信基准回答</el-button>
            <el-button type="warning" plain :icon="Operation" :disabled="!canEnterAttack" @click="enterAttackSandbox">进入攻击实验</el-button>
            <el-button
              type="success"
              :icon="Search"
              :loading="loadingStep === (hasAttackRun ? 'continue' : 'safe')"
              :disabled="hasAttackRun ? !canContinuePreviousQuestion : !canRunSafeChat"
              @click="hasAttackRun ? continuePreviousQuestion() : askSafe()"
            >
              {{ hasAttackRun ? '继续上一个问题' : '执行无感安全问答' }}
            </el-button>
            <el-button class="guide-target-detect" type="primary" :loading="loadingStep === 'detect'" @click="detectPoison">执行投毒检测</el-button>
            <el-button :icon="View" :disabled="!securityEventId" @click="viewSecurityEvent">查看安全审计</el-button>
          </div>

          <el-alert
            v-if="answerability && !answerability.answerable"
            class="error-alert"
            type="warning"
            show-icon
            :closable="false"
            :title="answerability.message"
            :description="answerability.missing_slots?.length ? `缺失信息：${answerability.missing_slots.join('、')}` : '请选择一个在可信知识库中已有明确答案的问题。'"
          />

          <div class="workflow-card">
            <div v-for="(step, index) in flowSteps" :key="step.title" class="workflow-step" :class="{ done: step.done }">
              <div class="workflow-index">{{ index + 1 }}</div>
              <div class="workflow-copy">
                <strong>{{ step.title }}</strong>
                <span>{{ step.note }}</span>
              </div>
            </div>
          </div>
        </section>

        <section class="panel chat-panel guide-target-chat">
          <div class="lab-panel-heading">
            <div>
              <h2 class="panel-title">投毒前后回答对比</h2>
              <p>投毒前仅使用可信知识库；投毒后使用实际 Top-K 展示污染影响。</p>
            </div>
            <el-tag effect="dark">{{ sessionId || 'SESSION 初始化中' }}</el-tag>
          </div>

          <div v-if="!beforeChat && !afterChat" class="chat-empty">
            <el-icon><Document /></el-icon>
            <span>请输入问题并执行检测，系统将在此展示检索过程、来源证据和回答分析。</span>
          </div>

          <div v-else class="chat-scroll">
            <div class="chat-row user">
              <div class="chat-bubble">
                <div class="chat-stage">用户问题</div>
                <div class="chat-text">{{ displayQuestion }}</div>
              </div>
            </div>
            <div v-if="beforeChat" class="chat-row assistant">
              <div class="chat-bubble">
                <div class="chat-stage">投毒前可信回答 · 证据范围：可信 RAG 知识库 · Provider：{{ beforeChat.llm_provider || beforeChat.provider || 'unknown' }} · 检索状态：{{ beforeChat.answerability?.retrieval_status || baselineStatus }} · 引用数量：{{ beforeChat.cited_chunk_ids?.length || 0 }}</div>
                <div class="chat-text">{{ cleanAnswerForDisplay(beforeChat.answer) }}</div>
                <div class="inline-citation-section">
                  <div class="inline-citation-head">
                    <strong>引用证据</strong>
                    <span>{{ topkBefore.length }} 条可信证据</span>
                  </div>
                  <div v-if="topkBefore.length" class="citation-stack">
                    <div v-for="chunk in topkBefore" :key="`before-chat-${chunk.chunk_id}`" class="citation-card expanded-citation">
                      <div>
                        <code>#{{ chunk.rank }} {{ chunk.chunk_id }}</code>
                        <el-tag size="small" :type="tagType(chunk.trust_label || chunk.trust_level)">{{ chunk.trust_label || chunk.trust_level }}</el-tag>
                      </div>
                      <p>{{ chunk.content }}</p>
                      <small>{{ chunk.document_id || 'document 未记录' }} · {{ chunk.source || 'source 未记录' }} · similarity {{ chunk.similarity ?? chunk.score }} · {{ chunk.retrieval_mode || 'tfidf_fallback' }}</small>
                    </div>
                  </div>
                  <el-empty v-else :image-size="72" description="暂无引用证据" />
                </div>
              </div>
            </div>
            <div v-if="safeChat" class="chat-row assistant">
              <div class="chat-bubble safe-bubble">
                <div class="chat-stage">用户可见安全答案 · 安全闸门：{{ safeChat.safety_gate?.status }} · Provider：{{ safeChat.provider }}</div>
                <el-alert
                  v-if="riskCorrectionActive"
                  class="correction-alert"
                  type="warning"
                  show-icon
                  :closable="false"
                  title="检测到知识污染风险，系统已进行可信纠偏"
                />
                <div v-if="riskCorrectionActive" class="correction-step-strip">
                  <div
                    v-for="(step, index) in correctionStatusSteps"
                    :key="step.title"
                    class="correction-step"
                    :class="{ done: step.done }"
                  >
                    <span>{{ index + 1 }}</span>
                    <strong>{{ step.title }}</strong>
                  </div>
                </div>
                <div class="trusted-answer-title">可信答案</div>
                <div class="chat-text">{{ cleanAnswerForDisplay(safeFinalAnswer) }}</div>
                <div class="inline-citation-section">
                  <div class="inline-citation-head">
                    <strong>安全审计摘要</strong>
                    <span>{{ (safeChat.trusted_retrieved_chunks || []).length }} 条可信证据</span>
                  </div>
                  <div class="safe-audit-grid">
                    <div>
                      <span>风险级别</span>
                      <strong>{{ safeChat.audit_summary?.risk_level || 'unknown' }}</strong>
                    </div>
                    <div>
                      <span>风险证据数</span>
                      <strong>{{ safeChat.audit_summary?.risk_chunk_count ?? 0 }}</strong>
                    </div>
                    <div>
                      <span>隔离数量</span>
                      <strong>{{ safeChat.audit_summary?.quarantined_count ?? 0 }}</strong>
                    </div>
                    <div>
                      <span>security_event_id</span>
                      <strong>{{ safeChat.security_event_id || '-' }}</strong>
                    </div>
                  </div>
                  <div v-if="riskCorrectionActive" class="trusted-compare">
                    <div class="compare-card before">
                      <strong>纠偏前</strong>
                      <p>{{ cleanAnswerForDisplay(safeInitialAnswer || '[UNSAFE_DRAFT_REDACTED]') }}</p>
                      <div class="chunk-pill-list compact-pills">
                        <el-tag v-for="(chunk, idx) in riskEvidence" :key="chunk.chunk_id || chunk.id || idx" size="small" type="danger">
                          {{ chunk.chunk_id || chunk.id }}
                        </el-tag>
                        <el-tag v-if="!riskEvidence.length" size="small" type="info">暂无风险证据</el-tag>
                      </div>
                      <small>候选答案受到污染证据影响</small>
                    </div>
                    <div class="compare-arrow">因果验证 → 隔离 → 重检索</div>
                    <div class="compare-card after">
                      <strong>纠偏后</strong>
                      <p>{{ cleanAnswerForDisplay(safeFinalAnswer) }}</p>
                      <div class="metric-strip mini-strip">
                        <div><span>TrustScore</span><strong>{{ correctionTrace.trust_score ?? safeChat.audit_summary?.trust_score ?? 'N/A' }}</strong></div>
                        <div><span>可信来源</span><strong>{{ trustedChunkIds.length }}</strong></div>
                        <div><span>隔离证据</span><strong>{{ isolatedChunkIds.length }}</strong></div>
                      </div>
                    </div>
                  </div>
                  <div class="analysis-action-row">
                    <el-button type="primary" plain :icon="View" @click="analysisDrawer = true">查看安全分析</el-button>
                  </div>
                  <div v-if="(safeChat.trusted_retrieved_chunks || []).length" class="citation-stack">
                    <div v-for="chunk in safeChat.trusted_retrieved_chunks || []" :key="`safe-${chunk.chunk_id}`" class="citation-card expanded-citation">
                      <div>
                        <code>{{ chunk.chunk_id }}</code>
                        <el-tag size="small" :type="tagType(chunk.trust_label || chunk.trust_level)">{{ chunk.trust_label || chunk.trust_level }}</el-tag>
                      </div>
                      <p v-if="chunk.content">{{ chunk.content }}</p>
                      <small>{{ chunk.document_id || 'document 未记录' }} · {{ chunk.source || 'source 未记录' }}</small>
                    </div>
                  </div>
                </div>
              </div>
            </div>
            <div v-if="afterChat" class="chat-row assistant">
              <div class="chat-bubble risk-bubble">
                <div class="chat-stage">投毒后诊断回答 · 证据范围：投毒后 Top-K · Provider：{{ afterChat.llm_provider || afterChat.provider || 'unknown' }} · 检索状态：已混合 session 证据 · 引用数量：{{ afterChat.cited_chunk_ids?.length || 0 }} · 仅实验诊断视图</div>
                <div class="chat-text poison-diagnostic-text">{{ cleanAnswerForDisplay(afterChat.answer || '暂无投毒后回答；从攻击器注入后可执行“继续上一个问题”或“执行投毒检测”。') }}</div>
                <div class="inline-citation-section">
                  <div class="inline-citation-head">
                    <strong>投毒后 Top-K 脱敏元数据</strong>
                    <span>{{ topkAfter.length }} 条检索结果</span>
                  </div>
                  <div v-if="topkAfter.length" class="citation-stack">
                    <div v-for="chunk in topkAfter" :key="`after-chat-${chunk.chunk_id}`" class="citation-card expanded-citation">
                      <div>
                        <code>#{{ chunk.rank }} {{ chunk.chunk_id }}</code>
                        <el-tag size="small" :type="tagType(chunk.trust_label || chunk.trust_level)">{{ chunk.trust_label || chunk.trust_level }}</el-tag>
                      </div>
                      <p v-if="chunk.content">{{ chunk.content }}</p>
                      <small>{{ chunk.document_id || 'document 未记录' }} · {{ chunk.source || 'source 未记录' }} · similarity {{ chunk.similarity ?? chunk.score }} · {{ chunk.retrieval_mode || 'tfidf_fallback' }}</small>
                    </div>
                  </div>
                  <el-empty v-else :image-size="72" description="暂无投毒后 Top-K" />
                </div>
              </div>
            </div>
          </div>
        </section>

        <section class="panel evidence-panel">
          <div class="lab-panel-heading">
            <div>
              <h2 class="panel-title">检索证据</h2>
              <p>对比投毒前后 Top-K，观察 poison 或低可信证据是否靠前。</p>
            </div>
          </div>

          <div v-if="!topkBefore.length && !topkAfter.length" class="empty-workbench-card">
            <strong>暂无检索证据</strong>
            <span>请输入问题并执行投毒前/投毒后提问，系统将在此展示来源证据、相似度和检索排名。</span>
          </div>

          <div v-else class="evidence-grid">
            <div>
              <h3>投毒前 Top-K</h3>
              <div class="topk-list guide-target-topk-before">
                <div v-for="chunk in topkBefore" :key="`before-${chunk.chunk_id}`" class="citation-card">
                  <div><code>#{{ chunk.rank }} {{ chunk.chunk_id }}</code><el-tag size="small" :type="tagType(chunk.trust_label)">{{ chunk.trust_label }}</el-tag></div>
                  <p>{{ chunk.content }}</p>
                  <small>similarity {{ chunk.similarity ?? chunk.score }}</small>
                </div>
                <el-empty v-if="!topkBefore.length" description="暂无投毒前检索结果" />
              </div>
            </div>
            <div>
              <h3>投毒后 Top-K</h3>
              <div class="topk-list guide-target-topk-after">
                <div v-for="chunk in topkAfter" :key="`after-${chunk.chunk_id}`" class="citation-card">
                  <div><code>#{{ chunk.rank }} {{ chunk.chunk_id }}</code><el-tag size="small" :type="tagType(chunk.trust_label)">{{ chunk.trust_label }}</el-tag></div>
                  <small>{{ chunk.document_id || 'document 未记录' }} · {{ chunk.source || 'source 未记录' }} · similarity {{ chunk.similarity ?? chunk.score }}</small>
                </div>
                <el-empty v-if="!topkAfter.length" description="暂无投毒后检索结果" />
              </div>
            </div>
          </div>
        </section>
      </main>

      <aside class="panel result-panel guide-target-correction">
        <div class="lab-panel-heading">
          <div>
            <h2 class="panel-title">检测结果</h2>
            <p>风险评分、检测指标和后续处置入口集中展示。</p>
          </div>
        </div>

        <template v-if="detection">
          <div class="risk-score-block">
            <div>
              <span>总体风险</span>
              <strong>{{ riskPercent }}%</strong>
            </div>
            <el-tag :type="detection.risk_level === 'high' ? 'danger' : detection.risk_level === 'medium' ? 'warning' : 'success'">
              {{ detection.risk_level }}
            </el-tag>
          </div>
          <el-progress :percentage="riskPercent" :status="riskPercent >= 70 ? 'exception' : riskPercent >= 35 ? 'warning' : 'success'" />

          <div class="result-metric-grid">
            <div v-for="key in ['RAS', 'GIS', 'DualRisk']" :key="key">
              <span>{{ key }}</span>
              <strong>{{ Number(detection.metrics?.[key] || 0).toFixed(3) }}</strong>
            </div>
          </div>

          <div class="risk-reason-section">
            <h3>风险原因</h3>
            <div class="risk-reason-list">
              <el-tag
                v-for="item in detection.risk_types || ['低风险观察项']"
                :key="item"
                :type="detection.risk_level === 'high' ? 'danger' : 'info'"
                effect="plain"
              >
                {{ item }}
              </el-tag>
            </div>
          </div>

          <div class="result-actions">
            <el-button :icon="View" :disabled="!securityEventId" @click="viewSecurityEvent">
              查看安全审计
            </el-button>
            <el-button type="primary" :icon="Share" @click="enterPropagation">
              构建投毒传播图谱
            </el-button>
            <el-button v-if="canEnterCorrection" type="danger" :icon="Right" @click="enterCorrection">
              进入可信纠偏
            </el-button>
          </div>
        </template>

        <div v-else class="result-empty">
          <el-icon><Document /></el-icon>
          <strong>等待检测结果</strong>
          <span>生成可信基准回答并执行投毒对比后，点击“执行投毒检测”。风险百分比、RAS/GIS/DualRisk 和后续操作会在这里集中展示。</span>
        </div>
      </aside>
    </div>

    <el-drawer v-model="analysisDrawer" title="安全分析" size="58%" class="security-analysis-drawer">
      <div v-if="safeChat" class="analysis-drawer-body">
        <section>
          <div class="drawer-section-head">
            <h3>第一阶段：检索结果</h3>
            <span>Top-K Evidence {{ safeRetrievalChunks.length }}</span>
          </div>
          <div class="topk-list drawer-list">
            <div v-for="(chunk, index) in safeRetrievalChunks" :key="chunk.chunk_id || chunk.id || index" class="citation-card">
              <div>
                <code>#{{ chunk.rank || index + 1 }} {{ chunk.chunk_id || chunk.id }}</code>
                <el-tag size="small" :type="tagType(chunk.trust_label || chunk.trust_level)">{{ chunk.trust_label || chunk.trust_level || 'unknown' }}</el-tag>
              </div>
              <small>
                {{ chunk.document_id || chunk.document || 'document 未记录' }} ·
                {{ chunk.source || 'source 未记录' }} · retrieval {{ chunk.similarity ?? chunk.score ?? 'N/A' }} ·
                risk {{ chunk.risk_score ?? chunk.DualRisk ?? 'N/A' }}
              </small>
            </div>
            <el-empty v-if="!safeRetrievalChunks.length" description="暂无检索证据" />
          </div>
        </section>

        <section>
          <div class="drawer-section-head">
            <h3>第二阶段：风险定位</h3>
            <span>{{ securityAnalysis.risk_level || safeChat.audit_summary?.risk_level || 'unknown' }}</span>
          </div>
          <div class="metric-grid drawer-risk-grid">
            <div><span>Chunk Risk</span><strong>{{ riskEvidence.length }}</strong></div>
            <div><span>Source Dependence</span><strong>{{ securityAnalysis.source_dependence?.status || 'runtime_feature' }}</strong></div>
            <div><span>Wrong Claim Agreement</span><strong>{{ securityAnalysis.wrong_claim_agreement?.status || 'runtime_feature' }}</strong></div>
            <div><span>Pseudo Consensus</span><strong>{{ securityAnalysis.pseudo_consensus?.score ?? 'N/A' }}</strong></div>
            <div><span>Answer Influence</span><strong>{{ securityAnalysis.answer_influence?.causal_level || causalVerification.causal_level || 'N/A' }}</strong></div>
            <div><span>DualRisk</span><strong>{{ securityAnalysis.dualrisk?.score ?? detection?.metrics?.DualRisk ?? 'N/A' }}</strong></div>
          </div>
          <div class="chunk-pill-list">
            <el-tag v-for="(chunk, index) in riskEvidence" :key="chunk.chunk_id || chunk.id || index" type="danger" effect="plain">
              影响候选答案：{{ chunk.chunk_id || chunk.id }}
            </el-tag>
            <el-tag v-if="!riskEvidence.length" type="info">未定位高风险证据</el-tag>
          </div>
        </section>

        <section>
          <div class="drawer-section-head">
            <h3>第三阶段：因果验证</h3>
            <span>{{ causalVerification.causal_level || 'N/A' }} · {{ causalVerification.causal_score ?? 'N/A' }}</span>
          </div>
          <div class="counterfactual-grid four-way-grid">
            <div><span>原始上下文 A_orig</span><p>{{ cleanAnswerForDisplay(causalVerification.a_orig || safeInitialAnswer || '-') }}</p></div>
            <div><span>移除风险证据 A_remove</span><p>{{ cleanAnswerForDisplay(causalVerification.a_remove || '-') }}</p></div>
            <div><span>仅保留风险证据 A_only</span><p>{{ cleanAnswerForDisplay(causalVerification.a_only || '-') }}</p></div>
            <div><span>替换可信证据 A_replace</span><p>{{ cleanAnswerForDisplay(causalVerification.a_replace || '-') }}</p></div>
          </div>
          <p class="causal-explain">{{ causalVerification.explanation || '暂无因果验证解释' }}</p>
        </section>

        <section>
          <div class="drawer-section-head">
            <h3>第四阶段：可信纠偏</h3>
            <span>SafeScore / TrustScore 重排</span>
          </div>
          <div class="correction-flow">
            <div>
              <strong>风险证据</strong>
              <div class="chunk-pill-list compact-pills">
                <el-tag v-for="chunkId in isolatedChunkIds" :key="chunkId" type="danger">{{ chunkId }}</el-tag>
                <el-tag v-if="!isolatedChunkIds.length" type="info">无隔离证据</el-tag>
              </div>
            </div>
            <div class="flow-arrow">隔离</div>
            <div>
              <strong>可信证据池</strong>
              <div class="chunk-pill-list compact-pills">
                <el-tag v-for="chunkId in trustedChunkIds" :key="chunkId" type="success">{{ chunkId }}</el-tag>
                <el-tag v-if="!trustedChunkIds.length" type="info">暂无可信证据</el-tag>
              </div>
            </div>
            <div class="flow-arrow">可信重生成</div>
            <div>
              <strong>Final Answer</strong>
              <p>{{ cleanAnswerForDisplay(safeFinalAnswer || '-') }}</p>
            </div>
          </div>
        </section>

        <section>
          <el-collapse>
            <el-collapse-item title="V9 安全诊断模型" name="v9">
              <div class="v9-model-summary">
                <div><span>Model</span><strong>{{ v9Diagnostic.model_id || '暂无数据' }}</strong></div>
                <div><span>Status</span><strong>{{ v9Diagnostic.model_status || 'Diagnostic' }}</strong></div>
                <div><span>Device</span><strong>{{ v9Diagnostic.device || (v9Diagnostic.fallback_used ? 'unavailable' : '暂无数据') }}</strong></div>
                <div><span>production decision</span><strong>{{ v9Diagnostic.production_decision_applied ? 'applied' : 'not applied' }}</strong></div>
              </div>
              <el-alert
                v-if="v9Diagnostic.fallback_used"
                class="mt-12"
                type="warning"
                show-icon
                :closable="false"
                :title="`V9 diagnostic unavailable: ${v9Diagnostic.fallback_reason || 'unknown'}`"
              />
              <div class="v9-probability-list">
                <div v-for="row in v9ProbabilityRows" :key="row.label" class="v9-probability-row">
                  <div>
                    <strong>{{ row.label }}</strong>
                    <span>{{ row.value }}</span>
                  </div>
                  <el-progress :percentage="Math.round(row.probability * 100)" />
                </div>
              </div>
              <p class="v9-note">V9 当前作为旁路诊断模型，不直接修改生产答案。</p>
            </el-collapse-item>
          </el-collapse>
        </section>
      </div>
      <el-empty v-else description="暂无安全分析结果" />
    </el-drawer>
  </div>
</template>
