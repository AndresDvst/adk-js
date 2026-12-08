/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {GroundingMetadata, LiveServerGoAway} from '@google/genai';
import {describe, expect, it} from 'vitest';
import {LiveResponseAggregator} from '../../src/utils/live_connection_utils.js';
import {liveServerMessage} from './live_server_message_test_utils.js';

describe('LiveResponseAggregator', () => {
  it('should yield usage metadata', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');
    const usageMetadata = {
      promptTokenCount: 10,
      candidatesTokenCount: 20,
      totalTokenCount: 30,
    };

    const generator = aggregator.processMessage(
      liveServerMessage({usageMetadata}),
    );
    const results = Array.from(generator);

    expect(results).toEqual([
      {
        usageMetadata,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('should stream text and yield full response on turnComplete', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    // Message 1: partial text
    const gen1 = aggregator.processMessage(
      liveServerMessage({
        serverContent: {
          modelTurn: {
            parts: [{text: 'Hello'}],
          },
        },
      }),
    );
    const res1 = Array.from(gen1);
    expect(res1).toEqual([
      {
        content: {parts: [{text: 'Hello'}]},
        modelVersion: 'gemini-2.5-flash',
        partial: true,
      },
    ]);

    // Message 2: partial text and turnComplete
    const gen2 = aggregator.processMessage(
      liveServerMessage({
        serverContent: {
          modelTurn: {
            parts: [{text: ' world!'}],
          },
          turnComplete: true,
          interrupted: false,
          groundingMetadata: {groundingChunks: []} as GroundingMetadata,
        },
      }),
    );
    const res2 = Array.from(gen2);
    expect(res2).toEqual([
      {
        content: {parts: [{text: ' world!'}]},
        modelVersion: 'gemini-2.5-flash',
        partial: true,
        interrupted: false,
      },
      {
        content: {
          role: 'model',
          parts: [{text: 'Hello world!'}],
        },
        partial: false,
        modelVersion: 'gemini-2.5-flash',
        groundingMetadata: {groundingChunks: []},
      },
      {
        turnComplete: true,
        modelVersion: 'gemini-2.5-flash',
        interrupted: false,
        groundingMetadata: {groundingChunks: []},
      },
    ]);
  });

  it('should flush text when transitioning between thought and non-thought', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    // Message 1: thought
    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {
              parts: [{text: 'Thinking...', thought: true}],
            },
          },
        }),
      ),
    );
    expect(res1).toEqual([
      {
        content: {parts: [{text: 'Thinking...', thought: true}]},
        modelVersion: 'gemini-2.5-flash',
        partial: true,
      },
    ]);

    // Message 2: transition to text
    const res2 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {
              parts: [{text: 'Answer is 42.'}],
            },
          },
        }),
      ),
    );
    expect(res2).toEqual([
      {
        content: {
          role: 'model',
          parts: [{text: 'Thinking...', thought: true}],
        },
        partial: false,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        content: {parts: [{text: 'Answer is 42.'}]},
        modelVersion: 'gemini-2.5-flash',
        partial: true,
      },
    ]);

    // Message 3: turn complete
    const res3 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            turnComplete: true,
          },
        }),
      ),
    );
    expect(res3).toEqual([
      {
        content: {
          role: 'model',
          parts: [{text: 'Answer is 42.'}],
        },
        partial: false,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        turnComplete: true,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('should handle input transcription partial and finished', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            inputTranscription: {text: 'hello', finished: false},
          },
        }),
      ),
    );
    expect(res1).toEqual([
      {
        inputTranscription: {text: 'hello', finished: false},
        partial: true,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);

    const res2 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            inputTranscription: {text: ' world', finished: true},
          },
        }),
      ),
    );
    expect(res2).toEqual([
      {
        inputTranscription: {text: ' world', finished: false},
        partial: true,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        inputTranscription: {text: 'hello world', finished: true},
        partial: false,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('should flush pending transcription on interrupted', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            inputTranscription: {text: 'hello', finished: false},
          },
        }),
      ),
    );
    expect(res1[0].inputTranscription).toEqual({
      text: 'hello',
      finished: false,
    });

    const res2 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            interrupted: true,
          },
        }),
      ),
    );
    expect(res2).toEqual([
      {
        inputTranscription: {text: 'hello', finished: true},
        partial: false,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        interrupted: true,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('should yield groundingMetadata on partial response', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {
              parts: [{text: 'Partial text'}],
            },
            groundingMetadata: {
              groundingChunks: [
                {web: {uri: 'https://google.com', title: 'Google'}},
              ],
            } as GroundingMetadata,
          },
        }),
      ),
    );
    expect(res1).toEqual([
      {
        content: {parts: [{text: 'Partial text'}]},
        partial: true,
        modelVersion: 'gemini-2.5-flash',
        groundingMetadata: {
          groundingChunks: [
            {web: {uri: 'https://google.com', title: 'Google'}},
          ],
        },
      },
    ]);
  });

  it('should buffer tool calls and yield at turnComplete for non-Gemini 3.x', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          toolCall: {
            functionCalls: [{name: 'tool_a', args: {x: 1}, id: '1'}],
          },
        }),
      ),
    );
    expect(res1).toEqual([]); // Buffered

    const res2 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            turnComplete: true,
          },
        }),
      ),
    );
    expect(res2).toEqual([
      {
        content: {
          role: 'model',
          parts: [{functionCall: {name: 'tool_a', args: {x: 1}, id: '1'}}],
        },
        modelVersion: 'gemini-2.5-flash',
      },
      {
        turnComplete: true,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('should yield tool calls immediately for Gemini 3.x', () => {
    const aggregator = new LiveResponseAggregator('gemini-3.1-flash-live');

    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          toolCall: {
            functionCalls: [{name: 'tool_a', args: {x: 1}, id: '1'}],
          },
        }),
      ),
    );
    expect(res1).toEqual([
      {
        content: {
          role: 'model',
          parts: [{functionCall: {name: 'tool_a', args: {x: 1}, id: '1'}}],
        },
        modelVersion: 'gemini-3.1-flash-live',
      },
    ]);
  });

  it('should yield session resumption update', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');
    const resumptionUpdate = {resumable: true};

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({sessionResumptionUpdate: resumptionUpdate}),
      ),
    );
    expect(res).toEqual([
      {
        liveSessionResumptionUpdate: resumptionUpdate,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('should yield go away', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');
    const goAway: LiveServerGoAway = {timeLeft: '10s'};

    const res = Array.from(
      aggregator.processMessage(liveServerMessage({goAway})),
    );
    expect(res).toEqual([
      {
        goAway,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('should yield a single final input transcription for Gemini 3.x', () => {
    const aggregator = new LiveResponseAggregator(
      'gemini-3.0-flash-live-preview',
    );

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            inputTranscription: {text: 'hello world', finished: true},
          },
        }),
      ),
    );

    expect(res).toEqual([
      {
        inputTranscription: {text: 'hello world', finished: true},
        partial: false,
        modelVersion: 'gemini-3.0-flash-live-preview',
      },
    ]);
  });

  it('should mark a Gemini 3.x input transcription final without the finished flag', () => {
    const aggregator = new LiveResponseAggregator(
      'gemini-3.0-flash-live-preview',
    );

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {inputTranscription: {text: 'hello world'}},
        }),
      ),
    );

    expect(res).toEqual([
      {
        inputTranscription: {text: 'hello world', finished: true},
        partial: false,
        modelVersion: 'gemini-3.0-flash-live-preview',
      },
    ]);
  });

  it('should yield nothing for a text-less input transcription on Gemini 3.x', () => {
    const aggregator = new LiveResponseAggregator(
      'gemini-3.0-flash-live-preview',
    );

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {inputTranscription: {finished: true}},
        }),
      ),
    );

    expect(res).toEqual([]);
  });

  it('should not re-emit input transcription on turnComplete for Gemini 3.x', () => {
    const aggregator = new LiveResponseAggregator(
      'gemini-3.0-flash-live-preview',
    );

    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            inputTranscription: {text: 'hello world', finished: true},
          },
        }),
      ),
    );
    expect(res1).toEqual([
      {
        inputTranscription: {text: 'hello world', finished: true},
        partial: false,
        modelVersion: 'gemini-3.0-flash-live-preview',
      },
    ]);

    const res2 = Array.from(
      aggregator.processMessage(
        liveServerMessage({serverContent: {turnComplete: true}}),
      ),
    );
    expect(res2).toEqual([
      {
        turnComplete: true,
        modelVersion: 'gemini-3.0-flash-live-preview',
      },
    ]);
  });

  it('should still yield partial and final input transcription for non-Gemini 3.x', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            inputTranscription: {text: 'hello world', finished: true},
          },
        }),
      ),
    );

    expect(res).toEqual([
      {
        inputTranscription: {text: 'hello world', finished: false},
        partial: true,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        inputTranscription: {text: 'hello world', finished: true},
        partial: false,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('splits mixed text and functionCall modelTurn into partial text, full text, and non-partial functionCall', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    const res1 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {role: 'model', parts: [{text: 'Earlier '}]},
          },
        }),
      ),
    );
    expect(res1).toHaveLength(1);

    const res2 = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {
              role: 'model',
              parts: [
                {text: 'checking'},
                {
                  functionCall: {
                    id: 'fc-1',
                    name: 'checkStatus',
                    args: {target: 'job-1'},
                  },
                },
              ],
            },
          },
        }),
      ),
    );

    expect(res2).toEqual([
      {
        content: {role: 'model', parts: [{text: 'checking'}]},
        partial: true,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        content: {role: 'model', parts: [{text: 'Earlier checking'}]},
        partial: false,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        content: {
          role: 'model',
          parts: [
            {
              functionCall: {
                id: 'fc-1',
                name: 'checkStatus',
                args: {target: 'job-1'},
              },
            },
          ],
        },
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
    expect(res2[2].partial).toBeUndefined();
  });

  it('preserves groundingMetadata on full text and turnComplete when mixed modelTurn ends a turn', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');
    const groundingMetadata: GroundingMetadata = {
      groundingChunks: [{web: {uri: 'https://example.com', title: 'Example'}}],
    };

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {
              role: 'model',
              parts: [
                {text: 'Checking'},
                {
                  functionCall: {
                    id: 'fc-2',
                    name: 'checkStatus',
                    args: {target: 'job-2'},
                  },
                },
              ],
            },
            turnComplete: true,
            interrupted: false,
            groundingMetadata,
          },
        }),
      ),
    );

    expect(res).toEqual([
      {
        content: {role: 'model', parts: [{text: 'Checking'}]},
        partial: true,
        interrupted: false,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        content: {role: 'model', parts: [{text: 'Checking'}]},
        partial: false,
        groundingMetadata,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        content: {
          role: 'model',
          parts: [
            {
              functionCall: {
                id: 'fc-2',
                name: 'checkStatus',
                args: {target: 'job-2'},
              },
            },
          ],
        },
        interrupted: false,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        turnComplete: true,
        interrupted: false,
        groundingMetadata,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);

    const nextTurn = Array.from(
      aggregator.processMessage(
        liveServerMessage({serverContent: {turnComplete: true}}),
      ),
    );
    expect(nextTurn).toEqual([
      {turnComplete: true, modelVersion: 'gemini-2.5-flash'},
    ]);
  });

  it('flushes pendingGroundingMetadata from an earlier chunk once onto full text in a mixed turnComplete message', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');
    const groundingMetadata: GroundingMetadata = {
      groundingChunks: [{web: {uri: 'https://example.com', title: 'Earlier'}}],
    };

    Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {role: 'model', parts: [{text: 'First '}]},
            groundingMetadata,
          },
        }),
      ),
    );

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {
              role: 'model',
              parts: [
                {text: 'second'},
                {functionCall: {id: 'fc-3', name: 'checkStatus', args: {}}},
              ],
            },
            turnComplete: true,
          },
        }),
      ),
    );

    expect(res).toEqual([
      {
        content: {role: 'model', parts: [{text: 'second'}]},
        partial: true,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        content: {role: 'model', parts: [{text: 'First second'}]},
        partial: false,
        groundingMetadata,
        modelVersion: 'gemini-2.5-flash',
      },
      {
        content: {
          role: 'model',
          parts: [{functionCall: {id: 'fc-3', name: 'checkStatus', args: {}}}],
        },
        modelVersion: 'gemini-2.5-flash',
      },
      {
        turnComplete: true,
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
  });

  it('keeps functionCall non-partial when paired with empty text', () => {
    const aggregator = new LiveResponseAggregator('gemini-2.5-flash');

    const res = Array.from(
      aggregator.processMessage(
        liveServerMessage({
          serverContent: {
            modelTurn: {
              parts: [
                {text: ''},
                {functionCall: {id: 'fc-4', name: 'checkStatus', args: {}}},
              ],
            },
          },
        }),
      ),
    );

    expect(res).toEqual([
      {
        content: {
          parts: [
            {text: ''},
            {functionCall: {id: 'fc-4', name: 'checkStatus', args: {}}},
          ],
        },
        modelVersion: 'gemini-2.5-flash',
      },
    ]);
    expect(res[0].partial).toBeUndefined();
  });
});
