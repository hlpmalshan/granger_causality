"""Memory-pressure safety; system-wide hard faults alone are diagnostic."""
import ctypes
import math
import mmap
import os
import psutil

MiB=1024**2
POLICY=dict(version=2,warmup_seconds=10.,consecutive_samples=3,maximum_sample_gap_seconds=7.5,
    low_available_memory_bytes=512*MiB,low_available_memory_fraction=.05,
    critical_available_memory_bytes=256*MiB,substantial_hard_paging_bytes_per_second=4*MiB)


def memory_snapshot():
    memory=psutil.virtual_memory()
    return dict(system_total_memory_bytes=int(memory.total),system_available_memory_bytes=int(memory.available))


def resource_sample(sampler,paging,**metadata):
    # Both native readers expose available RAM. The newer paging/memory
    # snapshot takes precedence; dictionary unpacking permits shared fields.
    return {**sampler.sample(),**paging.sample(),**metadata}


def pressure_diagnostics(row):
    available=row.get('system_available_memory_bytes')
    total=row.get('system_total_memory_bytes')
    if total is None and available is not None and row.get('system_used_memory_bytes') is not None:
        total=available+row['system_used_memory_bytes']
    memory_valid=bool(available is not None and total is not None and math.isfinite(available) and
        math.isfinite(total) and 0<=available<=total and total>0)
    low_limit=max(POLICY['low_available_memory_bytes'],POLICY['low_available_memory_fraction']*total) if memory_valid else None
    rates=[row.get(k) for k in ('pages_input_per_second','pages_output_per_second')]
    rates_valid=bool(row.get('paging_counter_available') and all(v is not None and math.isfinite(v) and v>=0 for v in rates))
    rate=sum(rates)*mmap.PAGESIZE if rates_valid else None
    return dict(paging_policy_version=POLICY['version'],memory_telemetry_available=memory_valid,
        low_available_memory_limit_bytes=low_limit,
        low_available_memory=bool(memory_valid and available<low_limit),
        critical_available_memory=bool(memory_valid and available<POLICY['critical_available_memory_bytes']),
        hard_paging_bytes_per_second=rate,
        substantial_hard_paging=bool(rates_valid and rate>=POLICY['substantial_hard_paging_bytes_per_second']),
        hard_paging_telemetry_available=rates_valid)


class PagingCounters:
    def __init__(self):
        self.available=False
        self.error=None
        self.query=None
        self.counters=[]
        if os.name!='nt':
            self.error='Native Windows PDH counters unavailable on this platform'
            return
        class ValueUnion(ctypes.Union):
            _fields_=[('doubleValue',ctypes.c_double),('largeValue',ctypes.c_longlong)]
        class FormattedValue(ctypes.Structure):
            _fields_=[('CStatus',ctypes.c_uint32),('value',ValueUnion)]
        self.value_type=FormattedValue
        try:
            self.pdh=ctypes.WinDLL('pdh.dll')
            self.pdh.PdhOpenQueryW.argtypes=[ctypes.c_wchar_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_void_p)]
            self.pdh.PdhAddEnglishCounterW.argtypes=[ctypes.c_void_p,ctypes.c_wchar_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_void_p)]
            self.pdh.PdhCollectQueryData.argtypes=[ctypes.c_void_p]
            self.pdh.PdhGetFormattedCounterValue.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_void_p,ctypes.POINTER(FormattedValue)]
            self.pdh.PdhCloseQuery.argtypes=[ctypes.c_void_p]
            query=ctypes.c_void_p()
            self._check(self.pdh.PdhOpenQueryW(None,0,ctypes.byref(query)))
            self.query=query
            for path in (r'\Memory\Pages Input/sec',r'\Memory\Pages Output/sec'):
                counter=ctypes.c_void_p()
                self._check(self.pdh.PdhAddEnglishCounterW(query,path,0,ctypes.byref(counter)))
                self.counters.append(counter)
            self._check(self.pdh.PdhCollectQueryData(query))
            self.available=True
        except (OSError,AttributeError) as error:
            self.error=str(error)
            self.close()

    @staticmethod
    def _check(status):
        if status:
            raise OSError('PDH error '+hex(status&0xffffffff))

    def sample(self):
        row=self._paging_sample()
        row.update(memory_snapshot())
        return {**row,**pressure_diagnostics(row)}

    def _paging_sample(self):
        if not self.available:
            return dict(paging_counter_available=False,pages_input_per_second=None,pages_output_per_second=None,
                paging_error=self.error,swap_io_counters_supported=False)
        try:
            self._check(self.pdh.PdhCollectQueryData(self.query))
            values=[]
            for counter in self.counters:
                value=self.value_type()
                self._check(self.pdh.PdhGetFormattedCounterValue(counter,0x200,None,ctypes.byref(value)))
                if value.CStatus not in (0,1):
                    raise OSError('PDH counter status '+hex(value.CStatus))
                rate=float(value.value.doubleValue)
                if not math.isfinite(rate) or rate<0:
                    raise OSError('Invalid PDH paging rate')
                values.append(rate)
            return dict(paging_counter_available=True,pages_input_per_second=values[0],pages_output_per_second=values[1],
                paging_error=None,swap_io_counters_supported=False)
        except OSError as error:
            return dict(paging_counter_available=False,pages_input_per_second=None,pages_output_per_second=None,
                paging_error=str(error),swap_io_counters_supported=False)

    def close(self):
        if self.query is not None:
            self.pdh.PdhCloseQuery(self.query)
            self.query=None
        self.available=False


def paging_safe(samples,warmup=10.,required=3):
    eligible=[r for r in samples if r['elapsed_seconds']>=warmup]
    if len(eligible)<required:
        return False,'INSUFFICIENT_OR_MISSING_PAGING_TELEMETRY'
    window=eligible[-required:]
    if any(right['elapsed_seconds']-left['elapsed_seconds']>POLICY['maximum_sample_gap_seconds']
           for left,right in zip(window,window[1:])):
        return False,'INSUFFICIENT_OR_MISSING_PAGING_TELEMETRY'
    diagnostics=[pressure_diagnostics(row) for row in window]
    if not all(d['memory_telemetry_available'] for d in diagnostics):
        return False,'INVALID_OR_MISSING_MEMORY_TELEMETRY'
    if all(d['critical_available_memory'] for d in diagnostics):
        return False,'SUSTAINED_CRITICAL_LOW_MEMORY'
    if not all(d['hard_paging_telemetry_available'] for d in diagnostics):
        return False,'INSUFFICIENT_OR_MISSING_PAGING_TELEMETRY'
    if all(d['low_available_memory'] and d['substantial_hard_paging'] for d in diagnostics):
        return False,'SUSTAINED_MEMORY_PRESSURE_WITH_HARD_PAGING'
    return True,'NO_SUSTAINED_MEMORY_PRESSURE'


def unsafe_pressure(reason):
    return reason in ('SUSTAINED_CRITICAL_LOW_MEMORY','SUSTAINED_MEMORY_PRESSURE_WITH_HARD_PAGING',
        'INVALID_OR_MISSING_MEMORY_TELEMETRY')
