using System.Diagnostics;
using System.Runtime.InteropServices;

namespace VectorSearch.Experiments;

/// <summary>
/// Pins timing runs to one of the fastest cores. Some CPUs mix faster and slower cores, and Windows can move a
/// thread between them, which made the same work time at 26 to 67 ms per query on the dev laptop.
/// Windows reports each logical processor's EfficiencyClass through GetSystemCpuSetInformation. Microsoft's docs
/// (SYSTEM_CPU_SET_INFORMATION, checked 2026-12-02): "CPU Sets with higher numerical values of this field have home
/// processors that are faster but less power-efficient than ones with lower values." Windows only; elsewhere nothing is pinned.
/// </summary>
public static class CpuPin
{
    /// <summary>(logical processor index, efficiency class) for each processor in group 0, or empty if unknown.</summary>
    public static IReadOnlyList<(int Index, int Class)> Processors()
    {
        if (!OperatingSystem.IsWindows()) return [];
        GetSystemCpuSetInformation(IntPtr.Zero, 0, out uint needed, IntPtr.Zero, 0);
        if (needed == 0) return [];
        var buffer = Marshal.AllocHGlobal((int)needed);
        try
        {
            if (!GetSystemCpuSetInformation(buffer, needed, out needed, IntPtr.Zero, 0)) return [];
            var result = new List<(int, int)>();
            // SYSTEM_CPU_SET_INFORMATION: Size (4), Type (4), then CpuSet: Id (4), Group (2),
            // LogicalProcessorIndex (1), CoreIndex (1), LastLevelCacheIndex (1), NumaNodeIndex (1), EfficiencyClass (1) ...
            for (int offset = 0; offset < needed;)
            {
                int size = Marshal.ReadInt32(buffer, offset);
                if (size <= 0) break;
                short group = Marshal.ReadInt16(buffer, offset + 12);
                if (group == 0)
                    result.Add((Marshal.ReadByte(buffer, offset + 14), Marshal.ReadByte(buffer, offset + 18)));
                offset += size;
            }
            return result;
        }
        finally { Marshal.FreeHGlobal(buffer); }
    }

    /// <summary>
    /// Runs <paramref name="work"/> with the process pinned to one logical processor of the highest efficiency class,
    /// at high priority, then restores the old affinity and priority. Returns the processor used, or -1 if not pinned.
    /// </summary>
    public static int RunPinned(Action work)
    {
        var fastest = Processors().OrderByDescending(p => p.Class).ThenBy(p => p.Index).Select(p => p.Index).DefaultIfEmpty(-1).First();
        if (!OperatingSystem.IsWindows() || fastest < 0 || fastest >= IntPtr.Size * 8) { work(); return -1; }

        var process = Process.GetCurrentProcess();
        var oldAffinity = process.ProcessorAffinity;
        var oldPriority = process.PriorityClass;
        try
        {
            process.ProcessorAffinity = (IntPtr)(1L << fastest);
            process.PriorityClass = ProcessPriorityClass.High;
            Thread.Yield(); // let the scheduler move this thread onto the pinned processor
            work();
            return fastest;
        }
        finally
        {
            process.ProcessorAffinity = oldAffinity;
            process.PriorityClass = oldPriority;
        }
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetSystemCpuSetInformation(IntPtr information, uint bufferLength, out uint returnedLength, IntPtr process, uint flags);
}
