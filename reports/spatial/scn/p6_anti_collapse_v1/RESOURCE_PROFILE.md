# CPU 및 메모리

|run|steps|종료 이유|RSS MiB|sec/step|
|---|---:|---|---:|---:|
|screen_a1|300|STEP_LIMIT|2124.8|1.516|
|screen_a2|300|STEP_LIMIT|2082.0|1.515|
|screen_fresh|263|TIME_LIMIT|2810.2|2.084|
|screen_fresh_late|233|SIGNAL|2815.3|2.103|
|screen_variance|300|STEP_LIMIT|2088.7|1.494|
|smoke_a1|10|STEP_LIMIT|2167.5|1.623|
|smoke_a2|10|STEP_LIMIT|2181.9|1.643|
|smoke_fresh|1|MemoryError:Resource budget reached: {'rss_mb': 3254.01953125, 'available_mb': 5078.28125, 'swap_mb': 1.28125, 'cpu_percent': 100.0}|3254.5|2.795|
|smoke_fresh_4096|10|STEP_LIMIT|2752.5|2.177|
|smoke_variance|10|STEP_LIMIT|2144.4|1.589|

신규 실행은 CPU4threads, worker0, 캐시 없음, RSS4096MiB/가용1536MiB 보호입니다. validation과 autograd 진단 비용을 포함한 총 seconds와 optimizer step_seconds는 다릅니다. Epoch100/200/300 검증 시간을 숨기지 않습니다. fresh는2제품 graph가 필요해 메모리와 시간이 더 큽니다. MemoryError 중단을 정상300step 성공으로 보고하지 않습니다. GPU 성능·VRAM은 미검증입니다.
