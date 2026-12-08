/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  getArtifactUri,
  InMemoryArtifactService,
  InputValidationError,
  type ArtifactVersion,
} from '@google/adk';
import type {Part} from '@google/genai';
import {describe, expect, it, vi} from 'vitest';
import {MAX_ARTIFACT_REFERENCE_DEPTH} from '../../src/artifacts/artifact_util.js';
import {runArtifactServiceTests} from './artifact_service_test_utils.js';

describe('InMemoryArtifactService', () => {
  runArtifactServiceTests(
    async () => new InMemoryArtifactService(),
    async () => {},
  );

  it('keeps artifacts with ambiguous path components isolated', async () => {
    const service = new InMemoryArtifactService();

    await service.saveArtifact({
      appName: 'app',
      userId: 'user',
      sessionId: 'session',
      filename: 'nested/report.txt',
      artifact: {text: 'artifact-a'},
    });
    await service.saveArtifact({
      appName: 'app',
      userId: 'user',
      sessionId: 'session/nested',
      filename: 'report.txt',
      artifact: {text: 'artifact-b'},
    });

    const artifactA = await service.loadArtifact({
      appName: 'app',
      userId: 'user',
      sessionId: 'session',
      filename: 'nested/report.txt',
    });
    const artifactB = await service.loadArtifact({
      appName: 'app',
      userId: 'user',
      sessionId: 'session/nested',
      filename: 'report.txt',
    });

    expect(artifactA?.text).toBe('artifact-a');
    expect(artifactB?.text).toBe('artifact-b');
  });

  it('keeps artifacts with ambiguous app and user components isolated', async () => {
    const service = new InMemoryArtifactService();

    await service.saveArtifact({
      appName: 'app',
      userId: 'nested/user',
      sessionId: 'session',
      filename: 'report.txt',
      artifact: {text: 'artifact-a'},
    });
    await service.saveArtifact({
      appName: 'app/nested',
      userId: 'user',
      sessionId: 'session',
      filename: 'report.txt',
      artifact: {text: 'artifact-b'},
    });

    const artifactA = await service.loadArtifact({
      appName: 'app',
      userId: 'nested/user',
      sessionId: 'session',
      filename: 'report.txt',
    });
    const artifactB = await service.loadArtifact({
      appName: 'app/nested',
      userId: 'user',
      sessionId: 'session',
      filename: 'report.txt',
    });

    expect(artifactA?.text).toBe('artifact-a');
    expect(artifactB?.text).toBe('artifact-b');
  });

  describe('canonicalUri', () => {
    const key = {appName: 'app0', userId: 'user0', sessionId: '123'};

    async function saveVersions(
      service: InMemoryArtifactService,
      filename: string,
      count: number,
    ): Promise<void> {
      for (let i = 0; i < count; i++) {
        await service.saveArtifact({
          ...key,
          filename,
          artifact: {text: `v${i}`},
        });
      }
    }

    it('builds a session-scoped memory:// URI for each version', async () => {
      const service = new InMemoryArtifactService();
      await saveVersions(service, 'filename', 4);

      const versions = await service.listArtifactVersions({
        ...key,
        filename: 'filename',
      });

      expect(versions.map((v) => v.canonicalUri)).toEqual([
        'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/0',
        'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/1',
        'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/2',
        'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/3',
      ]);
    });

    it('omits the session segment for user-scoped artifacts', async () => {
      const service = new InMemoryArtifactService();
      await saveVersions(service, 'user:document.pdf', 4);

      const versions = await service.listArtifactVersions({
        ...key,
        filename: 'user:document.pdf',
      });

      expect(versions.map((v) => v.canonicalUri)).toEqual([
        'memory://apps/app0/users/user0/artifacts/user:document.pdf/versions/0',
        'memory://apps/app0/users/user0/artifacts/user:document.pdf/versions/1',
        'memory://apps/app0/users/user0/artifacts/user:document.pdf/versions/2',
        'memory://apps/app0/users/user0/artifacts/user:document.pdf/versions/3',
      ]);
    });

    it('returns the canonical URI from getArtifactVersion', async () => {
      const service = new InMemoryArtifactService();
      await saveVersions(service, 'filename', 3);

      const second = await service.getArtifactVersion({
        ...key,
        filename: 'filename',
        version: 1,
      });
      const latest = await service.getArtifactVersion({
        ...key,
        filename: 'filename',
      });

      expect(second?.canonicalUri).toBe(
        'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/1',
      );
      expect(latest?.canonicalUri).toBe(
        'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/2',
      );
    });

    it('interpolates path segments verbatim', async () => {
      const service = new InMemoryArtifactService();
      await saveVersions(service, 'nested/report.txt', 1);

      const version = await service.getArtifactVersion({
        ...key,
        filename: 'nested/report.txt',
      });

      expect(version?.canonicalUri).toBe(
        'memory://apps/app0/users/user0/sessions/123/artifacts/nested/report.txt/versions/0',
      );
    });

    it('sets a canonical URI for fileData artifacts', async () => {
      const service = new InMemoryArtifactService();
      await service.saveArtifact({
        ...key,
        filename: 'report.pdf',
        artifact: {
          fileData: {
            fileUri: 'gs://bucket/report.pdf',
            mimeType: 'application/pdf',
          },
        },
      });

      const version = await service.getArtifactVersion({
        ...key,
        filename: 'report.pdf',
      });

      expect(version?.canonicalUri).toBe(
        'memory://apps/app0/users/user0/sessions/123/artifacts/report.pdf/versions/0',
      );
      expect(version?.mimeType).toBe('application/pdf');
    });
  });

  it('does not leak a session named user into other sessions', async () => {
    const service = new InMemoryArtifactService();

    await service.saveArtifact({
      appName: 'app',
      userId: 'user',
      sessionId: 'user',
      filename: 'foo.txt',
      artifact: {text: 'session-scoped'},
    });

    const keys = await service.listArtifactKeys({
      appName: 'app',
      userId: 'user',
      sessionId: 'other',
    });

    expect(keys).toEqual([]);
  });

  it('rejects with InputValidationError when sessionId is omitted or empty for session-scoped artifacts', async () => {
    const service = new InMemoryArtifactService();

    for (const badSessionId of [undefined, ''] as const) {
      const baseRequest = {
        appName: 'app',
        userId: 'user',
        sessionId: badSessionId,
        filename: 'report.txt',
      };

      await expect(
        service.saveArtifact({...baseRequest, artifact: {text: 'payload'}}),
      ).rejects.toBeInstanceOf(InputValidationError);
      await expect(service.loadArtifact(baseRequest)).rejects.toBeInstanceOf(
        InputValidationError,
      );
      await expect(service.deleteArtifact(baseRequest)).rejects.toBeInstanceOf(
        InputValidationError,
      );
      await expect(service.listVersions(baseRequest)).rejects.toBeInstanceOf(
        InputValidationError,
      );
      await expect(
        service.listArtifactVersions(baseRequest),
      ).rejects.toBeInstanceOf(InputValidationError);
      await expect(
        service.getArtifactVersion(baseRequest),
      ).rejects.toBeInstanceOf(InputValidationError);
    }
  });

  it('rejects with InputValidationError when sessionId is empty in listArtifactKeys', async () => {
    const service = new InMemoryArtifactService();

    await expect(
      service.listArtifactKeys({
        appName: 'app',
        userId: 'user',
        sessionId: '',
      }),
    ).rejects.toBeInstanceOf(InputValidationError);
  });

  describe('version metadata (createTime and mimeType)', () => {
    const key = {appName: 'app0', userId: 'user0', sessionId: '123'};

    it('records createTime and mimeType across session and user-prefixed versions', async () => {
      const fixedTimeMs = Date.UTC(2025, 0, 1, 12, 0, 0);
      vi.useFakeTimers();
      try {
        vi.setSystemTime(fixedTimeMs);
        const service = new InMemoryArtifactService();
        const payloads: Part[] = [
          {
            inlineData: {
              data: Buffer.from('v0').toString('base64'),
              mimeType: 'text/plain',
            },
          },
          {text: 'hello'},
          {
            fileData: {
              fileUri: 'gs://bucket/doc.pdf',
              mimeType: 'application/pdf',
            },
          },
          {
            fileData: {
              fileUri: getArtifactUri({
                ...key,
                filename: 'filename',
                version: 0,
              }),
              mimeType: 'text/plain',
            },
          },
        ];

        for (let i = 0; i < payloads.length; i++) {
          await service.saveArtifact({
            ...key,
            filename: 'filename',
            artifact: payloads[i],
            customMetadata: {key: `value${i}`},
          });
        }

        const expectedSessionVersions: ArtifactVersion[] = [
          {
            version: 0,
            canonicalUri:
              'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/0',
            customMetadata: {key: 'value0'},
            createTime: fixedTimeMs,
            mimeType: 'text/plain',
          },
          {
            version: 1,
            canonicalUri:
              'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/1',
            customMetadata: {key: 'value1'},
            createTime: fixedTimeMs,
            mimeType: 'text/plain',
          },
          {
            version: 2,
            canonicalUri:
              'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/2',
            customMetadata: {key: 'value2'},
            createTime: fixedTimeMs,
            mimeType: 'application/pdf',
          },
          {
            version: 3,
            canonicalUri:
              'memory://apps/app0/users/user0/sessions/123/artifacts/filename/versions/3',
            customMetadata: {key: 'value3'},
            createTime: fixedTimeMs,
          },
        ];

        const sessionVersions = await service.listArtifactVersions({
          ...key,
          filename: 'filename',
        });
        expect(sessionVersions).toEqual(expectedSessionVersions);
        expect(sessionVersions[3].mimeType).toBeUndefined();
        expect(
          await service.getArtifactVersion({...key, filename: 'filename'}),
        ).toEqual(expectedSessionVersions[3]);
        expect(
          await service.getArtifactVersion({
            ...key,
            filename: 'filename',
            version: 2,
          }),
        ).toEqual(expectedSessionVersions[2]);

        for (let i = 0; i < 2; i++) {
          await service.saveArtifact({
            ...key,
            filename: 'user:document.pdf',
            artifact: {
              inlineData: {
                data: Buffer.from(`u${i}`).toString('base64'),
                mimeType: 'application/pdf',
              },
            },
            customMetadata: {key: `user${i}`},
          });
        }

        const userVersions = await service.listArtifactVersions({
          ...key,
          filename: 'user:document.pdf',
        });
        expect(userVersions).toEqual([
          {
            version: 0,
            canonicalUri:
              'memory://apps/app0/users/user0/artifacts/user:document.pdf/versions/0',
            customMetadata: {key: 'user0'},
            createTime: fixedTimeMs,
            mimeType: 'application/pdf',
          },
          {
            version: 1,
            canonicalUri:
              'memory://apps/app0/users/user0/artifacts/user:document.pdf/versions/1',
            customMetadata: {key: 'user1'},
            createTime: fixedTimeMs,
            mimeType: 'application/pdf',
          },
        ]);
      } finally {
        vi.useRealTimers();
      }
    });

    it('returns undefined for negative and non-integer versions on loadArtifact and getArtifactVersion', async () => {
      const service = new InMemoryArtifactService();
      await service.saveArtifact({
        ...key,
        filename: 'report.txt',
        artifact: {text: 'v0'},
      });
      await service.saveArtifact({
        ...key,
        filename: 'report.txt',
        artifact: {text: 'v1'},
      });

      for (const badVersion of [-1, 1.5]) {
        expect(
          await service.loadArtifact({
            ...key,
            filename: 'report.txt',
            version: badVersion,
          }),
        ).toBeUndefined();
        expect(
          await service.getArtifactVersion({
            ...key,
            filename: 'report.txt',
            version: badVersion,
          }),
        ).toBeUndefined();
      }
    });

    it('isolates stored parts and customMetadata from caller mutations', async () => {
      const service = new InMemoryArtifactService();
      const part: Part = {
        inlineData: {
          data: Buffer.from('original').toString('base64'),
          mimeType: 'image/png',
        },
      };
      const nestedMetadata = {count: 1};
      const metadata: Record<string, unknown> = {
        source: 'upload',
        nested: nestedMetadata,
      };

      await service.saveArtifact({
        ...key,
        filename: 'img.png',
        artifact: part,
        customMetadata: metadata,
      });

      part.inlineData = undefined;
      metadata['source'] = 'tampered';
      nestedMetadata.count = 999;

      const loaded = await service.loadArtifact({
        ...key,
        filename: 'img.png',
      });
      expect(loaded?.inlineData?.data).toBe(
        Buffer.from('original').toString('base64'),
      );

      if (loaded) {
        loaded.inlineData = undefined;
      }
      const reloaded = await service.loadArtifact({
        ...key,
        filename: 'img.png',
      });
      expect(reloaded?.inlineData?.data).toBe(
        Buffer.from('original').toString('base64'),
      );

      const versionInfo = await service.getArtifactVersion({
        ...key,
        filename: 'img.png',
      });
      expect(versionInfo?.customMetadata).toEqual({
        source: 'upload',
        nested: {count: 1},
      });
      if (versionInfo?.customMetadata) {
        versionInfo.customMetadata['source'] = 'mutated-after-read';
      }
      const listed = await service.listArtifactVersions({
        ...key,
        filename: 'img.png',
      });
      expect(listed[0].customMetadata).toEqual({
        source: 'upload',
        nested: {count: 1},
      });
      if (listed[0].customMetadata) {
        listed[0].customMetadata['source'] = 'mutated-after-list';
      }
      const reread = await service.getArtifactVersion({
        ...key,
        filename: 'img.png',
      });
      expect(reread?.customMetadata).toEqual({
        source: 'upload',
        nested: {count: 1},
      });
    });
  });

  describe('rejected saves and empty payload handling', () => {
    const scope = {appName: 'app0', userId: 'user0', sessionId: '123'};

    it.each<
      [
        filename: string,
        existing: boolean,
        invalidArtifact: Part,
        match: string,
      ]
    >([
      ['report.txt', false, {}, 'Artifact must have either inlineData or text'],
      ['report.txt', true, {}, 'Artifact must have either inlineData or text'],
      [
        'report.txt',
        false,
        {inlineData: {mimeType: 'image/png'}},
        'Artifact inlineData must contain data',
      ],
      [
        'report.txt',
        false,
        {fileData: {}},
        'Artifact fileData must have a fileUri',
      ],
      [
        'report.txt',
        false,
        {fileData: {fileUri: 'artifact://invalid', mimeType: 'text/plain'}},
        'Invalid artifact reference URI',
      ],
      [
        'user:report.txt',
        false,
        {
          fileData: {
            fileUri:
              'artifact://apps/other/users/user0/artifacts/target/versions/0',
            mimeType: 'text/plain',
          },
        },
        'same app and user scope',
      ],
      [
        'report.txt',
        true,
        {
          fileData: {
            fileUri:
              'artifact://apps/app0/users/other-user/artifacts/target/versions/0',
            mimeType: 'text/plain',
          },
        },
        'same app and user scope',
      ],
      [
        'report.txt',
        true,
        {
          fileData: {
            fileUri:
              'artifact://apps/app0/users/user0/sessions/other-session/artifacts/target/versions/0',
            mimeType: 'text/plain',
          },
        },
        'same session scope',
      ],
    ])(
      'preserves catalog when %s (existing=%s) rejects invalid payload (%s)',
      async (filename, existing, invalidArtifact, match) => {
        const service = new InMemoryArtifactService();
        const previous: Part = {text: 'previous'};
        if (existing) {
          expect(
            await service.saveArtifact({
              ...scope,
              filename,
              artifact: previous,
            }),
          ).toBe(0);
        }

        const failure = service.saveArtifact({
          ...scope,
          filename,
          artifact: invalidArtifact,
        });
        await expect(failure).rejects.toBeInstanceOf(InputValidationError);
        await expect(failure).rejects.toThrow(match);

        expect(await service.listArtifactKeys(scope)).toEqual(
          existing ? [filename] : [],
        );
        expect(await service.listVersions({...scope, filename})).toEqual(
          existing ? [0] : [],
        );
        expect(await service.loadArtifact({...scope, filename})).toEqual(
          existing ? previous : undefined,
        );

        const replacement: Part = {text: 'replacement'};
        expect(
          await service.saveArtifact({
            ...scope,
            filename,
            artifact: replacement,
          }),
        ).toBe(existing ? 1 : 0);
        expect(await service.loadArtifact({...scope, filename})).toEqual(
          replacement,
        );
      },
    );

    it.each(['empty.txt', 'user:empty.txt'])(
      'round-trips empty text artifact for %s',
      async (filename) => {
        const service = new InMemoryArtifactService();
        await service.saveArtifact({
          ...scope,
          filename,
          artifact: {text: ''},
        });

        expect(await service.loadArtifact({...scope, filename})).toEqual({
          text: '',
        });
        expect(
          await service.loadArtifact({...scope, filename, version: 0}),
        ).toEqual({text: ''});
      },
    );

    it.each(['empty.bin', 'user:empty.bin'])(
      'round-trips explicitly empty non-tombstone inlineData for %s',
      async (filename) => {
        const service = new InMemoryArtifactService();
        const emptyPdf: Part = {
          inlineData: {data: '', mimeType: 'application/pdf'},
        };
        await service.saveArtifact({
          ...scope,
          filename,
          artifact: emptyPdf,
        });

        expect(await service.loadArtifact({...scope, filename})).toEqual(
          emptyPdf,
        );
      },
    );

    it('returns undefined for rewind tombstones while preserving earlier versions', async () => {
      const service = new InMemoryArtifactService();
      const initial: Part = {
        inlineData: {
          data: Buffer.from('v0').toString('base64'),
          mimeType: 'text/plain',
        },
      };
      await service.saveArtifact({
        ...scope,
        filename: 'report.txt',
        artifact: initial,
      });
      await service.saveArtifact({
        ...scope,
        filename: 'report.txt',
        artifact: {
          inlineData: {mimeType: 'application/octet-stream', data: ''},
        },
      });

      expect(
        await service.loadArtifact({...scope, filename: 'report.txt'}),
      ).toBeUndefined();
      expect(
        await service.loadArtifact({
          ...scope,
          filename: 'report.txt',
          version: 1,
        }),
      ).toBeUndefined();
      expect(
        await service.loadArtifact({
          ...scope,
          filename: 'report.txt',
          version: 0,
        }),
      ).toEqual(initial);
    });

    it('rejects non-structured-cloneable customMetadata and artifact values with InputValidationError', async () => {
      const service = new InMemoryArtifactService();
      const badMetadataFailure = service.saveArtifact({
        ...scope,
        filename: 'bad-meta.txt',
        artifact: {text: 'x'},
        customMetadata: {cb: () => 1},
      });
      await expect(badMetadataFailure).rejects.toBeInstanceOf(
        InputValidationError,
      );
      await expect(badMetadataFailure).rejects.toThrow(
        'customMetadata must be structured-cloneable.',
      );

      const badArtifactFailure = service.saveArtifact({
        ...scope,
        filename: 'bad-part.txt',
        artifact: {text: 'x', partMetadata: {cb: () => 1}},
      });
      await expect(badArtifactFailure).rejects.toBeInstanceOf(
        InputValidationError,
      );
      await expect(badArtifactFailure).rejects.toThrow(
        'artifact must be structured-cloneable.',
      );

      expect(await service.listArtifactKeys(scope)).toEqual([]);
    });
  });

  describe('artifact:// reference resolution', () => {
    const scope = {appName: 'app0', userId: 'user0', sessionId: '123'};

    it('resolves same-session, nested-filename, and user-scoped references', async () => {
      const service = new InMemoryArtifactService();
      await service.saveArtifact({
        ...scope,
        filename: 'folder/file456',
        artifact: {text: 'nested-target'},
      });
      await service.saveArtifact({
        appName: scope.appName,
        userId: scope.userId,
        filename: 'user:profile.txt',
        artifact: {text: 'user-target'},
      });

      await service.saveArtifact({
        ...scope,
        filename: 'nested-ref',
        artifact: {
          fileData: {
            fileUri: getArtifactUri({
              ...scope,
              filename: 'folder/file456',
              version: 0,
            }),
            mimeType: 'text/plain',
          },
        },
      });
      await service.saveArtifact({
        appName: scope.appName,
        userId: scope.userId,
        sessionId: 'other-session',
        filename: 'user-ref',
        artifact: {
          fileData: {
            fileUri: getArtifactUri({
              appName: scope.appName,
              userId: scope.userId,
              filename: 'user:profile.txt',
              version: 0,
            }),
            mimeType: 'text/plain',
          },
        },
      });

      expect(
        await service.loadArtifact({...scope, filename: 'nested-ref'}),
      ).toEqual({text: 'nested-target'});
      expect(
        await service.loadArtifact({
          appName: scope.appName,
          userId: scope.userId,
          sessionId: 'other-session',
          filename: 'user-ref',
        }),
      ).toEqual({text: 'user-target'});
    });

    it('rejects a user-namespaced reference pointing to another session on load', async () => {
      const service = new InMemoryArtifactService();
      await service.saveArtifact({
        appName: scope.appName,
        userId: scope.userId,
        sessionId: 'sess0',
        filename: 'secret.txt',
        artifact: {text: 'private'},
      });
      await service.saveArtifact({
        appName: scope.appName,
        userId: scope.userId,
        sessionId: 'sess0',
        filename: 'user:sharedRef',
        artifact: {
          fileData: {
            fileUri: getArtifactUri({
              appName: scope.appName,
              userId: scope.userId,
              sessionId: 'sess0',
              filename: 'secret.txt',
              version: 0,
            }),
          },
        },
      });

      await expect(
        service.loadArtifact({
          appName: scope.appName,
          userId: scope.userId,
          sessionId: 'sess1',
          filename: 'user:sharedRef',
        }),
      ).rejects.toThrow('same session scope');
    });

    it('rejects self-referential references and chains exceeding MAX_ARTIFACT_REFERENCE_DEPTH', async () => {
      const service = new InMemoryArtifactService();
      await service.saveArtifact({
        ...scope,
        filename: 'loop',
        artifact: {
          fileData: {
            fileUri: getArtifactUri({
              ...scope,
              filename: 'loop',
              version: 0,
            }),
          },
        },
      });
      await expect(
        service.loadArtifact({...scope, filename: 'loop'}),
      ).rejects.toThrow('maximum recursion depth');

      await service.saveArtifact({
        ...scope,
        filename: 'link0',
        artifact: {text: 'target'},
      });
      const chainLength = MAX_ARTIFACT_REFERENCE_DEPTH + 1;
      for (let i = 1; i <= chainLength; i++) {
        await service.saveArtifact({
          ...scope,
          filename: `link${i}`,
          artifact: {
            fileData: {
              fileUri: getArtifactUri({
                ...scope,
                filename: `link${i - 1}`,
                version: 0,
              }),
            },
          },
        });
      }

      expect(
        await service.loadArtifact({
          ...scope,
          filename: `link${MAX_ARTIFACT_REFERENCE_DEPTH}`,
        }),
      ).toEqual({text: 'target'});

      await expect(
        service.loadArtifact({...scope, filename: `link${chainLength}`}),
      ).rejects.toThrow('maximum recursion depth');
    });
  });
});
