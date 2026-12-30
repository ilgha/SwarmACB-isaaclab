"""Padded focal-agent recurrent batches shared by POCA, OC1 and OC2/OC3."""

import torch


class SequenceBatch:
    def __init__(self, buffer, indices, offsets):
        self.buffer = buffer
        self.env, self.agent, self.start, end = indices.unbind(1)
        times = self.start[:, None] + offsets
        self.valid = times < end[:, None]
        self.time = times.masked_fill(~self.valid, 0)

    def _padded(self, values):
        # Advanced indexing below produces a copy, never a view of the rollout.
        mask = self.valid.view(*self.valid.shape, *([1] * (values.ndim - 2)))
        return values.masked_fill_(~mask, 0)

    def group(self, name):
        values = getattr(self.buffer, name)
        return self._padded(values[self.time, self.env[:, None]])

    def focal(self, name):
        values = getattr(self.buffer, name)
        return self._padded(values[self.time, self.env[:, None], self.agent[:, None]])

    def initial_group(self, name):
        return getattr(self.buffer, name)[self.start, self.env]

    def initial_focal(self, name):
        return getattr(self.buffer, name)[self.start, self.env, self.agent]


def sequence_batches(buffer, sequence_length, mini_batch_size):
    """Keep environment/window/agent order and the original shuffle and drop-last rules."""
    time = buffer.ptr
    if not time:
        return
    length = max(1, min(int(sequence_length), time))
    per_batch = max(1, int(mini_batch_size) // length)
    # One host transfer of episode boundaries instead of synchronizing every tick.
    boundaries = (buffer.dones[:time] > 0.5).T.tolist()
    chunks = []
    for env, flags in enumerate(boundaries):
        start = 0
        for end, done in enumerate(flags, 1):
            if done or end == time:
                for t in range(start, end, length):
                    chunks.extend((env, agent, t, min(t + length, end)) for agent in range(buffer.num_agents))
                start = end
    order = torch.randperm(len(chunks), device=buffer.device)
    indices = torch.tensor(chunks, device=buffer.device)[order]
    offsets = torch.arange(length, device=buffer.device)
    for selected in indices.split(per_batch):
        if len(selected) == per_batch or len(chunks) < per_batch:
            yield SequenceBatch(buffer, selected, offsets)
