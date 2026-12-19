/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf.ast;

import java.nio.ByteBuffer;

/**
 * Enumeration of AST operators that can appear in a ternary operation.
 * NOTE: This must be kept in sync with `jni_to_ternary_operator` in CompiledExpression.cpp!
 */
public enum TernaryOperator {
  CONDITIONAL(0);

  private final byte nativeId;

  TernaryOperator(int nativeId) {
    this.nativeId = AstUtils.checkByte(nativeId);
  }

  int getSerializedSize() {
    return Byte.BYTES;
  }

  void serialize(ByteBuffer bb) {
    bb.put(nativeId);
  }
}
