<template>
  <div class="training-page">
    <el-card class="page-header">
      <template #header>
        <div class="card-header">
          <span>模型训练</span>
          <el-button type="primary" @click="showCreateDialog = true">
            <el-icon><Plus /></el-icon>
            创建训练任务
          </el-button>
        </div>
      </template>

      <!-- 训练任务列表 -->
      <el-table :data="taskList" v-loading="loading" stripe>
        <el-table-column prop="id" label="ID" width="80" />
        <el-table-column prop="task_uuid" label="任务ID" width="120" />
        <el-table-column prop="model_name" label="模型" width="120" />
        <el-table-column prop="status" label="状态" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusText(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="progress" label="进度" width="150">
          <template #default="{ row }">
            <el-progress :percentage="row.progress" :status="getProgressStatus(row.status)" />
          </template>
        </el-table-column>
        <el-table-column prop="current_epoch" label="当前轮数" width="120">
          <template #default="{ row }">
            {{ row.current_epoch }} / {{ row.epochs }}
          </template>
        </el-table-column>
        <el-table-column prop="device" label="设备" width="100" />
        <el-table-column prop="created_at" label="创建时间" width="180">
          <template #default="{ row }">
            {{ formatTime(row.created_at) }}
          </template>
        </el-table-column>
        <el-table-column label="操作" width="200" fixed="right">
          <template #default="{ row }">
            <el-button size="small" @click="viewMetrics(row)">查看指标</el-button>
            <el-button
              v-if="row.status === 'running'"
              size="small"
              type="danger"
              @click="stopTraining(row.id)"
            >
              停止
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <!-- 创建训练任务对话框 -->
    <el-dialog v-model="showCreateDialog" title="创建训练任务" width="600px">
      <el-form :model="createForm" label-width="120px">
        <el-form-item label="场景ID" required>
          <el-input-number v-model="createForm.scene_id" :min="1" />
        </el-form-item>
        <el-form-item label="基础模型">
          <el-select v-model="createForm.model_name">
            <el-option label="YOLOv11n" value="yolov11n" />
            <el-option label="YOLOv11s" value="yolov11s" />
            <el-option label="YOLOv11m" value="yolov11m" />
            <el-option label="YOLOv11l" value="yolov11l" />
            <el-option label="YOLOv11x" value="yolov11x" />
          </el-select>
        </el-form-item>
        <el-form-item label="训练轮数">
          <el-input-number v-model="createForm.epochs" :min="10" :max="500" />
        </el-form-item>
        <el-form-item label="批次大小">
          <el-input-number v-model="createForm.batch_size" :min="1" :max="64" />
        </el-form-item>
        <el-form-item label="图像尺寸">
          <el-input-number v-model="createForm.img_size" :min="320" :max="1280" :step="32" />
        </el-form-item>
        <el-form-item label="训练设备">
          <el-select v-model="createForm.device">
            <el-option label="CPU" value="cpu" />
            <el-option label="GPU 0" value="0" />
            <el-option label="GPU 1" value="1" />
          </el-select>
        </el-form-item>
        <el-form-item label="优化器">
          <el-select v-model="createForm.optimizer">
            <el-option label="SGD" value="SGD" />
            <el-option label="Adam" value="Adam" />
            <el-option label="AdamW" value="AdamW" />
          </el-select>
        </el-form-item>
        <el-form-item label="初始学习率">
          <el-input-number v-model="createForm.lr0" :min="0.0001" :max="0.1" :step="0.001" :precision="4" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="showCreateDialog = false">取消</el-button>
        <el-button type="primary" @click="createTrainingTask" :loading="creating">
          创建并启动
        </el-button>
      </template>
    </el-dialog>

    <!-- 训练指标对话框 -->
    <el-dialog v-model="showMetricsDialog" title="训练指标" width="900px">
      <div v-if="selectedTask">
        <h3>任务 {{ selectedTask.task_uuid }} 训练曲线</h3>
        <div ref="chartRef" style="height: 400px; margin-top: 20px;"></div>
      </div>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus } from '@element-plus/icons-vue'
import * as echarts from 'echarts'
import request from '@/utils/request'

// 任务列表
const taskList = ref([])
const loading = ref(false)

// 创建任务对话框
const showCreateDialog = ref(false)
const creating = ref(false)
const createForm = ref({
  scene_id: 1,
  model_name: 'yolov11n',
  epochs: 50,
  batch_size: 8,
  img_size: 640,
  device: 'cpu',
  optimizer: 'SGD',
  lr0: 0.01,
})

// 指标对话框
const showMetricsDialog = ref(false)
const selectedTask = ref(null)
const chartRef = ref(null)
let chartInstance = null
let pollingTimer = null

// 获取任务列表
const fetchTaskList = async () => {
  loading.value = true
  try {
    const res = await request.get('/training/tasks')
    taskList.value = res.data.items || []
  } catch (error) {
    ElMessage.error('获取任务列表失败')
  } finally {
    loading.value = false
  }
}

// 创建训练任务
const createTrainingTask = async () => {
  creating.value = true
  try {
    const res = await request.post('/training/start', createForm.value)
    ElMessage.success(res.data.message || '训练任务已创建')
    showCreateDialog.value = false
    fetchTaskList()
  } catch (error) {
    ElMessage.error(error.response?.data?.detail || '创建任务失败')
  } finally {
    creating.value = false
  }
}

// 停止训练
const stopTraining = async (taskId) => {
  try {
    await ElMessageBox.confirm('确定要停止这个训练任务吗？', '提示', {
      type: 'warning',
    })
    await request.post(`/training/stop/${taskId}`)
    ElMessage.success('训练任务已停止')
    fetchTaskList()
  } catch (error) {
    if (error !== 'cancel') {
      ElMessage.error('停止训练失败')
    }
  }
}

// 查看指标
const viewMetrics = async (task) => {
  selectedTask.value = task
  showMetricsDialog.value = true

  try {
    const res = await request.get(`/training/metrics/${task.id}`)
    const metrics = res.data.metrics || []

    // 渲染图表
    setTimeout(() => {
      renderChart(metrics)
    }, 100)
  } catch (error) {
    ElMessage.error('获取训练指标失败')
  }
}

// 渲染图表
const renderChart = (metrics) => {
  if (!chartRef.value || metrics.length === 0) return

  if (chartInstance) {
    chartInstance.dispose()
  }

  chartInstance = echarts.init(chartRef.value)

  const epochs = metrics.map(m => m.epoch)
  const boxLoss = metrics.map(m => m.box_loss)
  const clsLoss = metrics.map(m => m.cls_loss)
  const precision = metrics.map(m => m.precision)
  const recall = metrics.map(m => m.recall)
  const map50 = metrics.map(m => m.map50)

  const option = {
    title: {
      text: '训练指标曲线',
      left: 'center',
    },
    tooltip: {
      trigger: 'axis',
    },
    legend: {
      data: ['Box Loss', 'Cls Loss', 'Precision', 'Recall', 'mAP50'],
      top: 30,
    },
    grid: {
      left: '3%',
      right: '4%',
      bottom: '3%',
      containLabel: true,
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: epochs,
      name: 'Epoch',
    },
    yAxis: [
      {
        type: 'value',
        name: 'Loss',
        position: 'left',
      },
      {
        type: 'value',
        name: 'Metric',
        position: 'right',
        min: 0,
        max: 1,
      },
    ],
    series: [
      {
        name: 'Box Loss',
        type: 'line',
        data: boxLoss,
        yAxisIndex: 0,
        smooth: true,
      },
      {
        name: 'Cls Loss',
        type: 'line',
        data: clsLoss,
        yAxisIndex: 0,
        smooth: true,
      },
      {
        name: 'Precision',
        type: 'line',
        data: precision,
        yAxisIndex: 1,
        smooth: true,
      },
      {
        name: 'Recall',
        type: 'line',
        data: recall,
        yAxisIndex: 1,
        smooth: true,
      },
      {
        name: 'mAP50',
        type: 'line',
        data: map50,
        yAxisIndex: 1,
        smooth: true,
      },
    ],
  }

  chartInstance.setOption(option)
}

// 状态类型
const getStatusType = (status) => {
  const map = {
    pending: 'info',
    running: 'warning',
    completed: 'success',
    failed: 'danger',
    cancelled: 'info',
  }
  return map[status] || 'info'
}

// 状态文本
const getStatusText = (status) => {
  const map = {
    pending: '等待中',
    running: '训练中',
    completed: '已完成',
    failed: '失败',
    cancelled: '已取消',
  }
  return map[status] || status
}

// 进度状态
const getProgressStatus = (status) => {
  if (status === 'completed') return 'success'
  if (status === 'failed') return 'exception'
  return ''
}

// 格式化时间
const formatTime = (timeStr) => {
  if (!timeStr) return '-'
  const date = new Date(timeStr)
  return date.toLocaleString('zh-CN')
}

// 轮询训练状态
const startPolling = () => {
  pollingTimer = setInterval(() => {
    const hasRunning = taskList.value.some(t => t.status === 'running')
    if (hasRunning) {
      fetchTaskList()
    }
  }, 5000) // 每5秒轮询一次
}

const stopPolling = () => {
  if (pollingTimer) {
    clearInterval(pollingTimer)
    pollingTimer = null
  }
}

onMounted(() => {
  fetchTaskList()
  startPolling()
})

onUnmounted(() => {
  stopPolling()
  if (chartInstance) {
    chartInstance.dispose()
  }
})
</script>

<style scoped lang="scss">
.training-page {
  padding: 20px;

  .page-header {
    margin-bottom: 20px;
  }

  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
}
</style>
