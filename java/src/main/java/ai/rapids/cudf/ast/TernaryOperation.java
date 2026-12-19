/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package ai.rapids.cudf.ast;

import java.nio.ByteBuffer;

/** A ternary operation consisting of an operator and three operands. */
public class TernaryOperation extends AstExpression {
  private final TernaryOperator op;
  private final AstExpression condInput;
  private final AstExpression trueInput;
  private final AstExpression falseInput;

  public TernaryOperation(
      TernaryOperator op,
      AstExpression condInput,
      AstExpression trueInput,
      AstExpression falseInput) {
    this.op = op;
    this.condInput = condInput;
    this.trueInput = trueInput;
    this.falseInput = falseInput;
  }

  @Override
  int getSerializedSize() {
    return ExpressionType.TERNARY_EXPRESSION.getSerializedSize() +
        op.getSerializedSize() +
        condInput.getSerializedSize() +
        trueInput.getSerializedSize() +
        falseInput.getSerializedSize();
  }

  @Override
  void serialize(ByteBuffer bb) {
    ExpressionType.TERNARY_EXPRESSION.serialize(bb);
    op.serialize(bb);
    condInput.serialize(bb);
    trueInput.serialize(bb);
    falseInput.serialize(bb);
  }

  @Override
  public String toString() {
    return "(" + op + " " + condInput + " ? " + trueInput + " : " + falseInput + ")";
  }
}
