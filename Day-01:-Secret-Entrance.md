Solution: [day01.py](https://github.com/willkill07/AdventOfCode2025/blob/main/day01.py)

# AOC Community Fun Challenge

Featured Subreddit: /r/{insert your programming language here!} e.g. [/r/perl](https://old.reddit.com/r/perl)

> "Now I have a machine gun. Ho-ho-ho."
> — Hans Gruber, Die Hard (1988)
> ([Obligatory XKCD](https://xkcd.com/705/))
> (Die Hard is absolutely a Christmas movie and you will not change my mind)

We'll start off with an easy one today. Here's some ideas for your inspiration:

- Tell us why you chose this programming language
- Tell us what you learned about this programming language
- Solve today's puzzle by doing something funky with this programming language
  - GOTO, exec, and eval are fair game - everyone likes spaghetti, right?
  - The worse the code, the better we like it
  - To be fair, we like good code too!


Well, although in "Python" the language I chose to solve today's problem in is a domain specific language (DSL) called CuTe. So I think it's pretty _cute_ to reference today's language through `/r/cute`. The first problem of the year is usually pretty easy overall, but with simplicity comes challenges. Namely, I have decided ahead of time to solve every single day with solutions running on a GPU. The only problem with that is not all problems are inherently parallelizable. So there is some sweet irony in having Day 1 running completely on a GPU but only running on a single thread :)

# Solution

`day01.py` solves both parts by **simulating the safe dial mod 100**, but it does it on the GPU using **CuTe** with a single-thread kernel (only `tidx == 0` actually runs the loop).

## Input parsing (`read_input`)
- Reads `inputs/day01.in` line-by-line.
- Converts each rotation like `L68` / `R14` into a **signed integer**:
  - `L` becomes **negative**, `R` becomes **positive** (`signs * counts`).
- Moves the resulting integer array to the GPU (`cp.array(...)`) and wraps it as a `cute.Tensor`.

Relevant code:

```python
def read_input() -> cute.Tensor:
    with open("inputs/day01.in") as f:
        lines = np.array([line.strip() for line in f])
        signs = np.where(np.char.startswith(lines, "L"), -1, 1)
        counts = np.array([int(s[1:]) for s in lines], dtype=np.int32)
        joined = cp.array(signs * counts)
        return from_dlpack(joined)
```

## Core simulation (`compute_kernel`)

Common setup:
- Dial position starts at **50** (`start = 50`).
- Iterates each signed rotation `elem`.

```python
@cute.kernel
def compute_kernel(data: cute.Tensor, out: cute.Tensor, count_all: cutlass.Constexpr):  # noqa: C901
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        count = cute.Int32(0)
        start = cute.Int32(50)
        for row in cutlass.range(cute.size(data), unroll=32):
            elem = cute.Int32(data[row])
            prev = start

            # clockwise rotation correction
            while elem > 100:
                elem -= 100
                if cutlass.const_expr(count_all):
                    count += 1

            # counter-clockwise rotation correction
            while elem < -100:
                elem += 100
                if cutlass.const_expr(count_all):
                    count += 1

            # perform the movement and bound to [0, 99]
            start += elem
            if start >= 100:
                start -= 100
            if start < 0:
                start += 100

            if cutlass.const_expr(count_all):
                # add IFF we crossed or at zero
                if prev != 0 and (start == 0 or (elem > 0) == (start < prev)):
                    count += 1
            else:
                # add IFF we are at zero
                if start == 0:
                    count += 1
        out[0] = count
```

You'll see the code have a special conditional statement:

```python
if cutlass.const_expr(count_all):
```

This type of instruction informs CUTLASS to treat the passed boolean value as a compile-time known value when doing JIT kernel generation. This results in optimal code for each part without any extra work being done!

## Part 1 counting logic (end-of-rotation only)

For Part 1 (`count_all=False`), it increments the answer **only when the dial ends exactly at 0** after a rotation:

```python
else:
    # add IFF we are at zero
    if start == 0:
        count += 1
```

## Part 2 counting logic (any click hits 0)

For Part 2 (`count_all=True`), it counts:
1) **Full extra revolutions** (the `±100` normalization loops), and
2) **Whether the remaining movement crosses or lands on 0**.

After computing `prev` (start before move) and `start` (after move), it increments when:
- You didn’t start already at 0 (`prev != 0`), and
- Either you ended at 0 (`start == 0`), or you **crossed 0** during the move, detected by:

\((elem > 0) == (start < prev)\)

That condition is a wrap-around test: moving right normally increases `start`, but if you wrapped past 99 to a smaller number (`start < prev`), you crossed 0 (and similarly for left moves).

```python
if cutlass.const_expr(count_all):
    # add IFF we crossed or at zero
    if prev != 0 and (start == 0 or (elem > 0) == (start < prev)):
        count += 1
```

# Performance Analysis

We can profile the application using NVIDIA Nsight Systems:

```console
$ nsys profile uv run python day01.py
Collecting data...
1007 5820
Generating '/tmp/nsys-report-2a42.qdstrm'
[1/1] [========================100%] report1.nsys-rep
Generated:
        /home/wkillian/AdventOfCode2025/report1.nsys-rep
```

We can open this file in the Visual Profiler and show the events from the device (in my case an RTX PRO 6000 Blackwell Workstation Edition)

<img width="638" height="284" alt="Screenshot 2025-12-12 at 21 53 10" src="https://github.com/user-attachments/assets/9be12c24-8e30-4a1e-a35d-ef5ce7d69a18" />

The NVTX range annotations make it very easy to see high-level execution behavior and semantics:

<img width="1022" height="229" alt="Screenshot 2025-12-12 at 21 56 25" src="https://github.com/user-attachments/assets/e7b474c0-3a72-498c-ae31-00f33e47745b" />

The performance here is pretty terrible, but what isn't obviously reflected is the JIT kernel compilation and execution. Below is the highlighted kernel execution compared to the measured end-to-end time for Part 1.

<img width="1137" height="596" alt="Screenshot 2025-12-12 at 22 02 42" src="https://github.com/user-attachments/assets/f5928b20-ce30-4d10-b8da-5fa758f4dd59" />

And we can see similar behavior for Part 2:

<img width="1134" height="635" alt="Screenshot 2025-12-12 at 22 03 55" src="https://github.com/user-attachments/assets/410b43ff-486a-404a-bca2-22d112224ff6" />

Regardless, it's pretty nifty that we can write a JIT CUDA Kernel in Python with the CuTe Python DSL :)
