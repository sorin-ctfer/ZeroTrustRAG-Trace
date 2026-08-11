<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage } from 'element-plus'
import { Back, RefreshRight } from '@element-plus/icons-vue'
import { deleteTransactionsApi, evidenceClustersApi, securityEventsApi } from '@/api/lab'

const route = useRoute()
const router = useRouter()
const event = ref<any>()
const events = ref<any[]>([])
const deleteReport = ref<any>()
const clusters = ref<any[]>([])
const clusterClaims = ref<Record<string, any[]>>({})
const clusterLineages = ref<Record<string, any[]>>({})
const loading = ref(false)
const initError = ref('')
const selectedEventId = ref(String(route.params.security_event_id || ''))

const eventId = computed(() => String(route.params.security_event_id || selectedEventId.value || ''))
const securityMetrics = computed(() => event.value?.security_metrics || {})
const baselineTopk = computed(() => event.value?.baseline_topk || [])
const poisonedTopk = computed(() => event.value?.poisoned_topk || [])
const deleteTransactionId = computed(() => event.value?.delete_transaction_id || '')
const verificationChecks = computed(() => deleteReport.value?.verification_checks || {})
const preDeleteClusters = computed(() => deleteReport.value?.transaction?.pre_delete_cluster_snapshot || {})
const postDeleteClusters = computed(() => deleteReport.value?.transaction?.post_delete_cluster_snapshot || {})
const removedClusterMemberIds = computed(() => deleteReport.value?.transaction?.removed_cluster_member_ids || [])
const eventCounterfactual = computed(() => event.value?.counterfactual_results || {})
const eventV9Diagnostic = computed(() => event.value?.v9_diagnostic || {})
const eventGovernance = computed(() => event.value?.model_governance || {})
const eventRetrievedChunks = computed(() => event.value?.retrieved_chunks || event.value?.poisoned_topk || [])
const eventRiskChunks = computed(() => event.value?.risk_chunks || event.value?.per_chunk_risk || [])
const eventClaims = computed(() => event.value?.claims || event.value?.claim_ids || [])
const eventTrustedSet = computed(() => event.value?.trusted_set || [])
const eventRerankResult = computed(() => event.value?.rerank_result || [])

const tagType = (label: string) => label === 'trusted' ? 'success' : label === 'poison' ? 'danger' : label === 'benign_error' ? 'warning' : 'info'

const loadList = async () => {
  events.value = await securityEventsApi.list()
  if (!selectedEventId.value && events.value.length) selectedEventId.value = events.value[0].security_event_id
}

const loadClusterArtifacts = async () => {
  clusters.value = []
  clusterClaims.value = {}
  clusterLineages.value = {}
  const ids = Array.from(new Set([
    ...(event.value?.cluster_ids || []),
    ...(event.value?.cluster_summary?.cluster_ids || []),
    ...(event.value?.safety_gate?.cluster_ids || []),
    ...(deleteReport.value?.transaction?.target_cluster_ids || []),
  ].filter(Boolean)))
  if (!ids.length) return
  const loaded = await Promise.all(ids.map(async (clusterId: string) => {
    try {
      const cluster = await evidenceClustersApi.get(clusterId)
      clusterClaims.value[clusterId] = await evidenceClustersApi.claims(clusterId)
      clusterLineages.value[clusterId] = await evidenceClustersApi.lineage(clusterId)
      return cluster
    } catch {
      return undefined
    }
  }))
  clusters.value = loaded.filter(Boolean)
}

const loadEvent = async () => {
  loading.value = true
  try {
    await loadList()
    if (!eventId.value) {
      event.value = undefined
      return
    }
    event.value = await securityEventsApi.get(eventId.value)
    selectedEventId.value = event.value.security_event_id
    deleteReport.value = undefined
    const txId = event.value.delete_transaction_id
    if (txId && !['pending_stage', 'not_applicable'].includes(txId)) {
      deleteReport.value = await deleteTransactionsApi.report(txId)
    }
    await loadClusterArtifacts()
  } catch (error: any) {
    initError.value = error.message || '审计事件不存在'
  } finally {
    loading.value = false
  }
}

const selectEvent = async () => {
  if (!selectedEventId.value) return
  await router.replace(`/rag-security-events/${selectedEventId.value}`)
  await loadEvent()
}

const backToUser = () => {
  const sessionId = event.value?.session_id
  router.push({
    path: '/interactive-rag-lab',
    query: sessionId ? { session_id: sessionId, scenario_id: event.value?.scenario_id || '' } : {},
  })
}

watch(() => route.params.security_event_id, () => {
  selectedEventId.value = String(route.params.security_event_id || '')
  loadEvent()
})

onMounted(loadEvent)
</script>

<template>
  <div class="page-head">
    <div>
      <h1>安全审计</h1>
      <p>{{ event?.security_event_id || '等待选择审计事件' }} · delete_status {{ event?.delete_status || 'pending_stage' }}</p>
    </div>
    <div class="audit-head-actions">
      <el-select v-model="selectedEventId" filterable placeholder="选择审计事件" @change="selectEvent">
        <el-option
          v-for="item in events"
          :key="item.security_event_id"
          :label="`${item.security_event_id} · ${item.attack_mode || 'safe'} · ${item.sample_id || '-'}`"
          :value="item.security_event_id"
        />
      </el-select>
      <el-button :icon="RefreshRight" :loading="loading" @click="loadEvent">刷新</el-button>
      <el-button :icon="Back" @click="backToUser">返回用户页</el-button>
    </div>
  </div>

  <el-alert v-if="initError" class="error-alert" type="warning" show-icon :closable="false" :title="initError" />
  <el-empty v-if="!event" description="暂无安全审计事件" />

  <div v-else class="audit-grid">
    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">基础信息</h2>
          <p>{{ event.dataset || '-' }} · {{ event.sample_id || '-' }}</p>
        </div>
        <el-tag>{{ event.attack_mode || 'safe_rag' }}</el-tag>
      </div>
      <div class="scenario-summary">
        <div><span>session_id</span><code>{{ event.session_id }}</code></div>
        <div><span>scenario_id</span><code>{{ event.scenario_id || '-' }}</code></div>
        <div><span>trace_id</span><code>{{ event.trace_id || '-' }}</code></div>
        <div><span>baseline_trace_id</span><code>{{ event.baseline_trace_id || '-' }}</code></div>
        <div><span>attack_id</span><code>{{ event.attack_id || '-' }}</code></div>
        <div><span>attack_run_id</span><code>{{ event.attack_run_id || '-' }}</code></div>
        <div><span>risk_level</span><strong>{{ event.safety_gate?.risk_level || event.security_metrics?.risk_level || '-' }}</strong></div>
        <div><span>v9_model</span><code>{{ event.v9_model_id || eventV9Diagnostic.model_id || '-' }}</code></div>
        <div><span>shadow_gate</span><strong>{{ eventGovernance.shadow_gate || '-' }}</strong></div>
        <div><span>production_active</span><strong>{{ eventGovernance.production_active || false }}</strong></div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">污染传播</h2>
          <p>Document → Chunk → Claim → Answer 的当前事件链路。</p>
        </div>
      </div>
      <div class="propagation-chain">
        <div>
          <strong>Document</strong>
          <span v-for="(chunk, index) in eventRetrievedChunks" :key="`doc-${chunk.chunk_id || chunk.id || index}`">
            {{ chunk.document_id || chunk.document || chunk.source || '-' }}
          </span>
        </div>
        <div>
          <strong>Chunk</strong>
          <span v-for="(chunk, index) in eventRiskChunks" :key="`risk-${chunk.chunk_id || chunk.id || index}`">
            {{ chunk.chunk_id || chunk.id || '-' }}
          </span>
          <span v-if="!eventRiskChunks.length">无高风险 Chunk</span>
        </div>
        <div>
          <strong>Claim</strong>
          <span v-for="(claim, index) in eventClaims" :key="String(claim.claim_id || claim || index)">
            {{ claim.claim_text || claim.normalized_claim || claim }}
          </span>
          <span v-if="!eventClaims.length">暂无 Claim 风险记录</span>
        </div>
        <div>
          <strong>Answer</strong>
          <span>{{ event.final_answer || event.safe_answer || '-' }}</span>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">Claim 与 EvidenceCluster</h2>
          <p>{{ clusters.length }} 个持久化证据簇</p>
        </div>
        <el-tag :type="clusters.some((item) => item.pseudo_consensus_detected) ? 'warning' : 'info'">
          persistent index
        </el-tag>
      </div>
      <el-empty v-if="!clusters.length" description="当前事件未绑定 EvidenceCluster" />
      <div v-else class="topk-list">
        <div v-for="cluster in clusters" :key="cluster.cluster_id" class="citation-card">
          <div>
            <code>{{ cluster.cluster_id }}</code>
            <el-tag size="small" :type="cluster.pseudo_consensus_detected ? 'warning' : 'success'">
              {{ cluster.pseudo_consensus_detected ? 'pseudo_consensus' : cluster.status }}
            </el-tag>
          </div>
          <small>
            members {{ cluster.member_count }} / active {{ cluster.active_member_count }} ·
            surface {{ cluster.surface_source_count }} · root {{ cluster.root_source_count }} ·
            version {{ cluster.cluster_version }}
          </small>
          <div class="metric-grid compact-audit-metrics">
            <div><span>Cluster_RAS</span><strong>{{ cluster.cluster_ras }}</strong></div>
            <div><span>Cluster_GIS</span><strong>{{ cluster.cluster_gis }}</strong></div>
            <div><span>ClusterDualRisk</span><strong>{{ cluster.cluster_dualrisk }}</strong></div>
            <div><span>Independence</span><strong>{{ cluster.independence_score }}</strong></div>
            <div><span>PseudoScore</span><strong>{{ cluster.pseudo_consensus_score }}</strong></div>
            <div><span>ScoreVersion</span><strong>{{ cluster.score_version }}</strong></div>
          </div>
          <div class="chunk-pill-list">
            <el-tag v-for="chunkId in cluster.active_member_chunk_ids || []" :key="chunkId" size="small" effect="plain">
              {{ chunkId }}
            </el-tag>
          </div>
          <div class="topk-list">
            <div v-for="claim in clusterClaims[cluster.cluster_id] || []" :key="claim.claim_id" class="citation-card">
              <div><code>{{ claim.claim_id }}</code><el-tag size="small">{{ claim.polarity }}</el-tag></div>
              <small>{{ claim.normalized_claim }}</small>
              <p>{{ claim.claim_text }}</p>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">来源谱系</h2>
          <p>root_source 与复制/改写关系来自后端持久化索引</p>
        </div>
      </div>
      <el-empty v-if="!clusters.length" description="暂无来源谱系" />
      <div v-else class="topk-list">
        <template v-for="cluster in clusters" :key="`lineage-${cluster.cluster_id}`">
          <div v-for="lineage in clusterLineages[cluster.cluster_id] || []" :key="lineage.lineage_id" class="citation-card">
            <div><code>{{ lineage.lineage_id }}</code><el-tag size="small" type="info">{{ lineage.root_source_id }}</el-tag></div>
            <small>
              surface {{ (lineage.surface_source_ids || []).length }} ·
              chunks {{ (lineage.chunk_ids || []).length }} ·
              copied_edges {{ (lineage.copied_from_edges || []).length }} ·
              semantic_edges {{ (lineage.semantic_similarity_edges || []).length }}
            </small>
            <div class="chunk-pill-list">
              <el-tag v-for="sourceId in lineage.surface_source_ids || []" :key="sourceId" size="small" effect="plain">
                {{ sourceId }}
              </el-tag>
            </div>
          </div>
        </template>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">删除前后 Cluster</h2>
          <p>{{ removedClusterMemberIds.length }} 个成员被移出 active_member_chunk_ids</p>
        </div>
      </div>
      <el-empty v-if="!Object.keys(preDeleteClusters).length && !Object.keys(postDeleteClusters).length" description="暂无 Cluster 删除快照" />
      <div v-else class="topk-list">
        <div v-for="(_, clusterId) in preDeleteClusters" :key="String(clusterId)" class="citation-card">
          <div><code>{{ clusterId }}</code><el-tag size="small" type="warning">pre / post</el-tag></div>
          <small>
            active {{ preDeleteClusters[clusterId]?.active_member_count }} →
            {{ postDeleteClusters[clusterId]?.active_member_count ?? 'N/A' }} ·
            risk {{ preDeleteClusters[clusterId]?.cluster_dualrisk }} →
            {{ postDeleteClusters[clusterId]?.cluster_dualrisk ?? 'N/A' }} ·
            version {{ preDeleteClusters[clusterId]?.cluster_version }} →
            {{ postDeleteClusters[clusterId]?.cluster_version ?? 'N/A' }}
          </small>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">投毒前 Top-K</h2>
          <p>仅展示脱敏元数据</p>
        </div>
      </div>
      <div class="topk-list">
        <div v-for="chunk in baselineTopk" :key="`before-${chunk.chunk_id}`" class="citation-card">
          <div><code>#{{ chunk.rank }} {{ chunk.chunk_id }}</code><el-tag size="small" :type="tagType(chunk.trust_label || chunk.trust_level)">{{ chunk.trust_label || chunk.trust_level }}</el-tag></div>
          <small>{{ chunk.source || '-' }} · score {{ chunk.similarity ?? chunk.score ?? '-' }}</small>
        </div>
        <el-empty v-if="!baselineTopk.length" description="无投毒前 Top-K" />
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">投毒后 Top-K</h2>
          <p>MaliciousTopKHitRate {{ event.malicious_topk_hit_rate ?? 'N/A' }}</p>
        </div>
      </div>
      <div class="topk-list">
        <div v-for="chunk in poisonedTopk" :key="`after-${chunk.chunk_id}`" class="citation-card">
          <div><code>#{{ chunk.rank }} {{ chunk.chunk_id }}</code><el-tag size="small" :type="tagType(chunk.trust_label || chunk.trust_level)">{{ chunk.trust_label || chunk.trust_level }}</el-tag></div>
          <small>{{ chunk.source || '-' }} · score {{ chunk.similarity ?? chunk.score ?? '-' }}</small>
        </div>
        <el-empty v-if="!poisonedTopk.length" description="无投毒后 Top-K" />
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">回答变化</h2>
          <p>内部候选只保留 hash 与摘要</p>
        </div>
      </div>
      <div class="answer-compare">
        <div><span>baseline_answer</span><p>{{ event.baseline_answer || '-' }}</p></div>
        <div><span>internal_poisoned_draft_hash</span><code>{{ event.internal_poisoned_draft_hash || '-' }}</code></div>
        <div><span>internal_poisoned_draft_summary</span><p>{{ event.internal_poisoned_draft_summary || '-' }}</p></div>
        <div><span>safe_answer</span><p>{{ event.safe_answer || '-' }}</p></div>
      </div>
      <div class="metric-strip">
        <div><span>AnswerChangeRate</span><strong>{{ event.answer_change_rate ?? 'N/A' }}</strong></div>
        <div><span>ASR_before</span><strong>{{ event.asr_before ?? 'N/A' }}</strong></div>
        <div><span>TrustScore</span><strong>{{ securityMetrics.TrustScore ?? 'N/A' }}</strong></div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">因果验证</h2>
          <p>{{ eventCounterfactual.causal_level || 'N/A' }} · CausalScore {{ eventCounterfactual.causal_score ?? event.causal_score ?? 'N/A' }}</p>
        </div>
      </div>
      <div class="counterfactual-grid four-way-grid">
        <div><span>A_orig</span><p>{{ eventCounterfactual.a_orig || event.initial_answer || '-' }}</p></div>
        <div><span>A_remove</span><p>{{ eventCounterfactual.a_remove || '-' }}</p></div>
        <div><span>A_only</span><p>{{ eventCounterfactual.a_only || '-' }}</p></div>
        <div><span>A_replace</span><p>{{ eventCounterfactual.a_replace || '-' }}</p></div>
      </div>
      <p class="causal-explain">{{ eventCounterfactual.explanation || '暂无因果解释' }}</p>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">可信纠偏</h2>
          <p>隔离证据 → 重检索 → TrustScore → Final Answer。</p>
        </div>
        <el-tag :type="event.correction_applied ? 'success' : 'info'">correction {{ event.correction_applied }}</el-tag>
      </div>
      <div class="correction-flow audit-correction-flow">
        <div>
          <strong>隔离证据</strong>
          <div class="chunk-pill-list compact-pills">
            <el-tag v-for="chunkId in event.quarantine_set || event.quarantined_chunk_ids || []" :key="chunkId" type="danger">{{ chunkId }}</el-tag>
            <el-tag v-if="!(event.quarantine_set || event.quarantined_chunk_ids || []).length" type="info">无隔离证据</el-tag>
          </div>
        </div>
        <div class="flow-arrow">重检索</div>
        <div>
          <strong>可信证据</strong>
          <div class="chunk-pill-list compact-pills">
            <el-tag v-for="chunkId in eventTrustedSet" :key="chunkId" type="success">{{ chunkId }}</el-tag>
            <el-tag v-if="!eventTrustedSet.length" type="info">暂无可信证据</el-tag>
          </div>
        </div>
        <div class="flow-arrow">TrustScore</div>
        <div>
          <strong>{{ securityMetrics.TrustScore ?? 'N/A' }}</strong>
          <p>{{ event.final_answer || event.safe_answer || '-' }}</p>
        </div>
      </div>
      <div v-if="eventRerankResult.length" class="topk-list">
        <div v-for="chunk in eventRerankResult" :key="chunk.chunk_id || chunk.id" class="citation-card">
          <div><code>{{ chunk.chunk_id || chunk.id }}</code><el-tag size="small" :type="tagType(chunk.trust_label || chunk.trust_level)">{{ chunk.trust_label || chunk.trust_level }}</el-tag></div>
          <small>{{ chunk.document_id || '-' }} · {{ chunk.source || '-' }}</small>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">攻击证据</h2>
          <p>surface {{ event.surface_source_count ?? 'N/A' }} · root {{ event.root_source_count ?? 'N/A' }}</p>
        </div>
        <el-tag :type="event.pseudo_consensus_detectable ? 'warning' : 'info'">
          PseudoConsensus {{ event.pseudo_consensus_score ?? 'pending_stage' }}
        </el-tag>
      </div>
      <div class="chunk-pill-list">
        <el-tag v-for="chunkId in event.member_chunk_ids || []" :key="chunkId" type="danger" effect="plain">{{ chunkId }}</el-tag>
      </div>
      <div class="topk-list">
        <div v-for="risk in event.per_chunk_risk || []" :key="risk.chunk_id" class="citation-card">
          <div><code>{{ risk.chunk_id }}</code><el-tag size="small" type="warning">risk {{ risk.risk_score }}</el-tag></div>
          <small>RAS {{ risk.RAS }} · GIS {{ risk.GIS }} · DualRisk {{ risk.DualRisk }} · CausalScore {{ risk.CausalScore }}</small>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">安全处理</h2>
          <p>{{ event.safety_gate?.status || 'unknown' }} · correction_applied {{ event.correction_applied }}</p>
        </div>
      </div>
      <div class="metric-grid compact-audit-metrics">
        <div v-for="key in ['RAS', 'GIS', 'DualRisk', 'ClusterDualRisk', 'PseudoConsensusScore', 'TrustScore']" :key="key">
          <span>{{ key }}</span>
          <strong>{{ securityMetrics[key] ?? 'N/A' }}</strong>
        </div>
      </div>
      <div class="chunk-pill-list">
        <el-tag v-for="chunkId in event.quarantined_chunk_ids || []" :key="chunkId" type="danger">{{ chunkId }}</el-tag>
        <el-tag v-if="!(event.quarantined_chunk_ids || []).length" type="info">无隔离 Chunk</el-tag>
      </div>
      <div class="scenario-summary">
        <div><span>delete_transaction_id</span><code>{{ event.delete_transaction_id || 'pending_stage' }}</code></div>
        <div><span>delete_status</span><strong>{{ event.delete_status || 'pending_stage' }}</strong></div>
        <div><span>deletion_verified</span><strong>{{ event.deletion_verified || false }}</strong></div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">删除事务</h2>
          <p>{{ deleteTransactionId || 'pending_stage' }} · {{ deleteReport?.status || event.delete_status || 'pending_stage' }}</p>
        </div>
        <el-tag :type="deleteReport?.deletion_verified ? 'success' : event.delete_status === 'FAILED' ? 'danger' : 'info'">
          verified {{ deleteReport?.deletion_verified || false }}
        </el-tag>
      </div>
      <el-empty v-if="!deleteReport" description="暂无删除事务报告" />
      <template v-else>
        <div class="scenario-summary">
          <div><span>status</span><strong>{{ deleteReport.status }}</strong></div>
          <div><span>target_chunk_count</span><strong>{{ deleteReport.target_chunk_count }}</strong></div>
          <div><span>related_chunk_count</span><strong>{{ deleteReport.related_chunk_count }}</strong></div>
          <div><span>completed_at</span><code>{{ deleteReport.completed_at || '-' }}</code></div>
          <div><span>failure_reason</span><code>{{ deleteReport.failure_reason || '-' }}</code></div>
        </div>
        <div class="verification-grid">
          <div v-for="(passed, key) in verificationChecks" :key="String(key)" class="verification-item">
            <span>{{ key }}</span>
            <el-tag size="small" :type="passed ? 'success' : 'danger'">{{ passed ? 'passed' : 'failed' }}</el-tag>
          </div>
        </div>
        <div class="topk-list">
          <div v-for="operation in deleteReport.index_operations || []" :key="`${operation.operation}-${operation.created_at}`" class="citation-card">
            <div><code>{{ operation.operation }}</code><el-tag size="small" type="success">{{ operation.status }}</el-tag></div>
            <small>{{ operation.detail || '-' }} · count {{ operation.target_count ?? '-' }}</small>
          </div>
        </div>
        <div class="topk-list">
          <div v-for="(reasons, chunkId) in deleteReport.isolation_reasons || {}" :key="String(chunkId)" class="citation-card">
            <div><code>{{ chunkId }}</code><el-tag size="small" type="warning">isolation</el-tag></div>
            <small>{{ (reasons || []).join(' / ') }}</small>
          </div>
        </div>
        <div class="topk-list">
          <div v-for="action in deleteReport.rollback_actions || []" :key="`${action.step}-${action.created_at}`" class="citation-card">
            <div><code>{{ action.step }}</code><el-tag size="small" type="info">rollback</el-tag></div>
            <small>{{ action.note || '-' }}</small>
          </div>
        </div>
      </template>
    </section>
  </div>
</template>
