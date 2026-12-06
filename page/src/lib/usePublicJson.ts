import { useEffect, useState } from 'react'
import { publicUrl } from './paths.ts'

export function usePublicJson<T>(file: string): { data: T | null; error: string | null } {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let live = true
    fetch(publicUrl(file))
      .then((response) => {
        if (!response.ok) throw new Error(`Could not load ${file} (${response.status})`)
        return response.json() as Promise<T>
      })
      .then((json) => {
        if (live) setData(json)
      })
      .catch((reason: unknown) => {
        if (live) setError(reason instanceof Error ? reason.message : 'Could not load data')
      })
    return () => {
      live = false
    }
  }, [file])

  return { data, error }
}
