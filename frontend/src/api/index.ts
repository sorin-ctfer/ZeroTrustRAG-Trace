import axios from 'axios'

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE || '/api',
  timeout: 180000,
})

export const unwrap = <T>(response: { data: { success?: boolean; data: T; error?: string | { message?: string; code?: string } } }): T => {
  if (response.data.success === false) {
    const error = response.data.error
    throw new Error(typeof error === 'string' ? error : error?.message || error?.code || '请求失败')
  }
  return response.data.data
}
