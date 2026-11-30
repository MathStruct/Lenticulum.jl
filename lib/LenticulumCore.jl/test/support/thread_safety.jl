# A bounded ready queue allows the parent to wait for every task before opening the gate.
function q9_concurrent(f; count = max(4, 2 * Threads.nthreads()))
    ready = Channel{Nothing}(count)
    start = Base.Event()
    local tasks
    @sync begin
        tasks = map(1:count) do i
            Threads.@spawn begin
                put!(ready, nothing)
                wait(start)
                f(i)
            end
        end
        foreach(_ -> take!(ready), tasks)
        notify(start)
    end
    return fetch.(tasks)
end
