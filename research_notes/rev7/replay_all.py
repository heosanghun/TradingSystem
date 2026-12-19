"""Repeat the retrospective comparisons with the current accounting implementation."""
import compare,exits,clocks,guard
for mod in (compare,exits,clocks,guard):
    print('start',mod.__name__,flush=True)
    mod.main()
print('complete',flush=True)
