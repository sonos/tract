import {test} from 'node:test';
import assert from 'node:assert/strict';
import {holdMask, showMask} from './mask-hold.mjs';

const near = (value, expected) => assert.ok(Math.abs(value - expected) < 1e-9, `${value} is not ${expected}`);

test('a sure score replaces the previous mask', () => {
  assert.equal(holdMask(1, 0).blended, 0);
  assert.equal(holdMask(0, 1).blended, 1);
  assert.equal(holdMask(1, 0).shown, 0);
  assert.equal(holdMask(0, 1).shown, 1);
});

test('a split score keeps 70% of the previous mask', () => {
  near(holdMask(1, 0.5).blended, 0.85);
  near(holdMask(0, 0.5).blended, 0.15);
  assert.equal(holdMask(1, 0.5).shown, 1);
});

test('a moderate background score does not knock out a person', () => {
  assert.ok(holdMask(1, 0.3).shown > 0.85);
});

test('the previous mask fades over repeated split scores', () => {
  let previous = 1;
  for (let i = 0; i < 10; i++) previous = holdMask(previous, 0.5).blended;
  assert.ok(Math.abs(previous - 0.5) < 0.02);
});

test('the mix swings less than the scores around one half', () => {
  const swing = values => Math.max(...values) - Math.min(...values);
  const scores = [0.4, 0.6, 0.4, 0.6, 0.4, 0.6, 0.4, 0.6];
  let previous = 0.5;
  const mixed = scores.map(score => (previous = holdMask(previous, score).blended));
  assert.ok(swing(mixed) < 0.75 * swing(scores));
});

test('the picture is flat at both ends and has no jump between them', () => {
  assert.equal(showMask(0), 0);
  assert.equal(showMask(0.2), 0);
  assert.equal(showMask(0.7), 1);
  assert.equal(showMask(1), 1);
  for (let i = 0; i < 100; i++) {
    const step = showMask((i + 1) / 100) - showMask(i / 100);
    assert.ok(step >= 0 && step < 0.04, `step of ${step} at ${i / 100}`);
  }
});
