<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { CircleCheck, Lock, RefreshRight, Warning } from '@element-plus/icons-vue'
import { modelGovernanceApi } from '@/api/lab'

const loading = ref(false)
const error = ref('')
const status = ref<any>()

const loadStatus = async () => {
  loading.value = true
  error.value = ''
  try {
    status.value = await modelGovernanceApi.status()
  } catch (err: any) {
    error.value = err.message || '模型治理状态读取失败'
  } finally {
    loading.value = false
  }
}

const v9 = computed(() => status.value?.v9 || {})
const training = computed(() => status.value?.training_validation || {})
const assisted = computed(() => status.value?.assisted_pilot || {})
const human = computed(() => status.value?.human_pilot || {})
const gates = computed(() => status.value?.gates || {})
const governance = computed(() => status.value?.governance || {})
const blockers = computed(() => governance.value.blocked_reason || [])

const displayValue = (value: any, fallback = '暂无数据') => {
  if (value === undefined || value === null || value === '') return fallback
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(4)
  return String(value)
}

const statusTag = (value: any) => {
  const text = String(value || '').toLowerCase()
  if (text.includes('completed') || text === 'passed') return 'success'
  if (text.includes('blocked') || text.includes('disabled') || text.includes('ineligible')) return 'danger'
  if (text.includes('waiting') || text.includes('partial') || text.includes('diagnostic')) return 'warning'
  if (text.includes('unavailable')) return 'info'
  return 'primary'
}

const boolTag = (value: any) => value ? 'success' : 'danger'
const boolText = (value: any) => value ? 'true' : 'false'

const lifecycleRows = computed(() => [
  {
    title: 'V9 Public Training',
    status: training.value.v9_public_training?.status,
    detail: training.value.v9_public_training?.model_id,
    meta: training.value.v9_public_training?.stage_b_created_at,
  },
  {
    title: 'V9 Public + Aux',
    status: training.value.v9_public_aux_training?.status,
    detail: training.value.v9_public_aux_training?.model_id,
    meta: training.value.v9_public_aux_training?.auxiliary_training?.enabled
      ? `aux ${training.value.v9_public_aux_training?.auxiliary_training?.row_count || 0}`
      : '',
  },
  {
    title: 'Cross Dataset',
    status: training.value.cross_dataset_validation?.status,
    detail: `${displayValue(training.value.cross_dataset_validation?.row_count, '0')} rows`,
    meta: `macro_f1 ${displayValue(training.value.cross_dataset_validation?.macro_f1_mean)}`,
  },
  {
    title: 'Final Holdout',
    status: training.value.final_holdout?.status,
    detail: `${displayValue(training.value.final_holdout?.row_count, '0')} rows`,
    meta: `opened ${displayValue(training.value.final_holdout?.sealed_holdout_opened_at)}`,
  },
  {
    title: 'AI-Assisted Pilot',
    status: assisted.value.status,
    detail: `${displayValue(assisted.value.frozen_labels, '0')} frozen assisted labels`,
    meta: `kappa ${displayValue(assisted.value.overall_kappa)}`,
  },
  {
    title: 'Human Pilot',
    status: human.value.status,
    detail: `A ${displayValue(human.value.annotation_a?.accepted_count, '0')} / B ${displayValue(human.value.annotation_b?.accepted_count, '0')}`,
    meta: `pairs ${displayValue(human.value.accepted_pairs, '0')}`,
  },
  {
    title: 'Shortcut Audit',
    status: assisted.value.shortcut_status,
    detail: assisted.value.shortcut_status,
    meta: 'assisted gate effect: none',
  },
  {
    title: 'Shadow / Production',
    status: gates.value.candidate_shadow_gate || training.value.production,
    detail: `shadow ${boolText(gates.value.shadow_gate_unlocked)}`,
    meta: `production ${boolText(gates.value.production_active)}`,
  },
])

onMounted(loadStatus)
</script>

<template>
  <div class="page-head">
    <div>
      <h1>RAG 安全模型治理</h1>
      <p>训练完成不等于生产放行；V9 当前只作为旁路诊断模型，Human Pilot 与 Shadow Gate 仍按真实门禁执行。</p>
    </div>
    <el-button :icon="RefreshRight" :loading="loading" @click="loadStatus">刷新</el-button>
  </div>

  <el-alert v-if="error" class="error-alert" type="warning" show-icon :closable="false" :title="error" />
  <el-empty v-if="!status && !loading" description="暂无模型治理数据" />

  <template v-if="status">
    <section class="panel governance-alert">
      <el-icon><Lock /></el-icon>
      <div>
        <strong>零信任上线状态</strong>
        <span>AI-Assisted Pilot 只能证明工程链路可跑通，不能替代真实 Human Pilot，也不能解除 Shadow / Production Gate。</span>
      </div>
      <el-tag :type="statusTag(gates.candidate_shadow_gate)">{{ gates.candidate_shadow_gate || 'blocked' }}</el-tag>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">治理链路</h2>
          <p>模型训练、跨数据集验证、Pilot 验证和上线门禁均来自后端真实状态。</p>
        </div>
      </div>
      <div class="governance-flow">
        <div v-for="row in lifecycleRows" :key="row.title" class="governance-stage">
          <div class="stage-head">
            <strong>{{ row.title }}</strong>
            <el-tag size="small" :type="statusTag(row.status)">{{ displayValue(row.status) }}</el-tag>
          </div>
          <span>{{ displayValue(row.detail) }}</span>
          <small>{{ displayValue(row.meta) }}</small>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">V9 诊断模型</h2>
          <p>{{ displayValue(v9.model_id) }} · {{ displayValue(v9.status) }}</p>
        </div>
        <el-tag type="warning">Diagnostic</el-tag>
      </div>
      <div class="metric-grid governance-metrics">
        <div><span>available</span><strong>{{ boolText(v9.available) }}</strong></div>
        <div><span>device</span><strong>{{ displayValue(v9.device) }}</strong></div>
        <div><span>cuda_available</span><strong>{{ boolText(v9.cuda_available) }}</strong></div>
        <div><span>loaded_at</span><strong>{{ displayValue(v9.loaded_at) }}</strong></div>
        <div><span>production_active</span><strong>{{ boolText(v9.production_active) }}</strong></div>
        <div><span>production_eligible</span><strong>{{ boolText(v9.production_eligible) }}</strong></div>
        <div><span>stage_a_checkpoint</span><strong>{{ displayValue(v9.stage_a_checkpoint) }}</strong></div>
        <div><span>stage_b_checkpoint</span><strong>{{ displayValue(v9.stage_b_checkpoint) }}</strong></div>
      </div>
      <el-alert
        class="mt-12"
        type="info"
        show-icon
        :closable="false"
        title="V9 当前作为旁路诊断模型，不直接修改生产答案。"
      />
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">AI-Assisted Pilot</h2>
          <p>工程验证，非 Human Pilot。</p>
        </div>
        <el-tag :type="statusTag(assisted.status)">{{ displayValue(assisted.status) }}</el-tag>
      </div>
      <div class="stat-grid assisted-pilot-grid">
        <div class="stat-card"><div class="label">A annotations</div><div class="value">{{ displayValue(assisted.a_annotations, '0') }}</div></div>
        <div class="stat-card"><div class="label">B annotations</div><div class="value">{{ displayValue(assisted.b_annotations, '0') }}</div></div>
        <div class="stat-card"><div class="label">Disagreement cases</div><div class="value">{{ displayValue(assisted.disagreements, '0') }}</div></div>
        <div class="stat-card"><div class="label">Frozen assisted labels</div><div class="value">{{ displayValue(assisted.frozen_labels, '0') }}</div></div>
        <div class="stat-card"><div class="label">Overall Cohen's kappa</div><div class="value">{{ displayValue(assisted.overall_kappa) }}</div></div>
        <div class="stat-card"><div class="label">Disagreement fields</div><div class="value">{{ displayValue(assisted.disagreement_fields, '0') }}</div></div>
      </div>
      <div class="gate-note-list">
        <el-alert
          v-if="assisted.agreement_status"
          :type="statusTag(assisted.agreement_status)"
          show-icon
          :closable="false"
          :title="assisted.agreement_status === 'blocked_low_annotation_agreement' ? '一致性单项门禁未通过' : assisted.agreement_status"
        />
        <el-alert
          v-if="assisted.shortcut_status"
          :type="statusTag(assisted.shortcut_status)"
          show-icon
          :closable="false"
          :title="assisted.shortcut_status === 'blocked_dataset_shortcut' ? '检测到潜在数据捷径，禁止用于生产解锁' : assisted.shortcut_status"
        />
      </div>
    </section>

    <section class="panel">
      <div class="lab-panel-heading">
        <div>
          <h2 class="panel-title">真实 Human Pilot 与门禁</h2>
          <p>真实 A/B 双人标注未完成时，Shadow 与 Production 保持 blocked/disabled。</p>
        </div>
      </div>
      <div class="scenario-summary">
        <div><span>Human Pilot</span><strong>{{ displayValue(human.status) }}</strong></div>
        <div><span>A accepted</span><strong>{{ displayValue(human.annotation_a?.accepted_count, '0') }}</strong></div>
        <div><span>B accepted</span><strong>{{ displayValue(human.annotation_b?.accepted_count, '0') }}</strong></div>
        <div><span>Frozen pilot labels</span><strong>{{ displayValue(human.frozen_pilot_labels, '0') }}</strong></div>
        <div><span>Shadow Gate</span><strong>{{ displayValue(gates.candidate_shadow_gate) }}</strong></div>
        <div><span>Shadow unlocked</span><el-tag :type="boolTag(gates.shadow_gate_unlocked)">{{ boolText(gates.shadow_gate_unlocked) }}</el-tag></div>
        <div><span>Production active</span><el-tag :type="boolTag(gates.production_active)">{{ boolText(gates.production_active) }}</el-tag></div>
        <div><span>Production eligible</span><el-tag :type="boolTag(gates.production_eligible)">{{ boolText(gates.production_eligible) }}</el-tag></div>
      </div>
      <div class="blocker-list">
        <div v-for="item in blockers" :key="item" class="blocker-row">
          <el-icon><Warning /></el-icon>
          <span>{{ item }}</span>
        </div>
        <div v-if="!blockers.length" class="blocker-row ok">
          <el-icon><CircleCheck /></el-icon>
          <span>暂无 blocker</span>
        </div>
      </div>
    </section>
  </template>
</template>
