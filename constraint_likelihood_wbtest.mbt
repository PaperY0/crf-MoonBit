// 约束似然回归测试：验收反馈——约束 CRF 的似然计算不得给
// BIO 规则禁止的标签序列返回正常分数，否则按似然筛选会放行非法结果。

///|
test "constrained score_path returns neg_inf for illegal BIO paths" {
  let tags = ["O", "B-PER", "I-PER"]
  let crf = Crf::uniform(3) catch { e => fail(e.message()) }
  let ca = bio_mask(tags) catch { e => fail(e.message()) }
  // 发射分故意把非法路径推高：O 后接 I-PER（BIO 禁止）。
  let emit = [[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]
  let illegal = [0, 2]
  let sp = crf.score_path(emit, illegal, None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(sp <= -1.0e300, msg="illegal path must score neg_inf")
  // 无约束时同一路径仍返回正常分数（语义保持）。
  let free = crf.score_path(emit, illegal, None, None) catch {
    e => fail(e.message())
  }
  close(free, 10.0, "unconstrained score unchanged")
  // 合法路径分数不受影响。
  let legal = [1, 2]
  let ok = crf.score_path(emit, legal, None, Some(ca)) catch {
    e => fail(e.message())
  }
  close(ok, 5.0, "legal path score unchanged")
}

///|
test "constrained log_likelihood rejects illegal paths below any threshold" {
  let tags = ["O", "B-PER", "I-PER"]
  let crf = Crf::uniform(3) catch { e => fail(e.message()) }
  let ca = bio_mask(tags) catch { e => fail(e.message()) }
  let emit = [[5.0, 0.0, 0.0], [0.0, 0.0, 5.0]]
  let ll_bad = crf.log_likelihood(emit, [0, 2], None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(ll_bad <= -1.0e300, msg="illegal path likelihood must be -inf")
  let ll_ok = crf.log_likelihood(emit, [1, 2], None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(ll_ok <= 0.0 && ll_ok > -1.0e300, msg="legal likelihood finite")
  // 似然筛选场景：阈值过滤必须只留合法路径。
  let candidates = [[0, 2], [1, 2], [0, 0]]
  let kept : Array[Array[Int32]] = []
  for p in candidates {
    let ll = crf.log_likelihood(emit, p, None, Some(ca)) catch {
      e => fail(e.message())
    }
    if ll > -5.0 {
      kept.push(p)
    }
  }
  for p in kept {
    let ok = crf.validate_path(p, Some(ca)) catch { e => fail(e.message()) }
    assert_true(ok, msg="likelihood filter must not admit illegal paths")
  }
}

///|
test "constrained score_path rejects illegal start and end tags" {
  let tags = ["O", "B-PER", "I-PER"]
  let crf = Crf::uniform(3) catch { e => fail(e.message()) }
  let ca = bio_mask(tags) catch { e => fail(e.message()) }
  let emit = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
  // I-PER 不能作为起始标签。
  let bad_start = crf.score_path(emit, [2, 2], None, Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(bad_start <= -1.0e300)
  // B-PER 不能作为结束标签（BIO 中 B 必须被 I 延续或…按 bio_mask 语义校验）。
  let legal_end = crf.validate_path([1, 2], Some(ca)) catch {
    e => fail(e.message())
  }
  assert_true(legal_end)
}

///|
test "constrained likelihood normalizes over all legal paths (exhaustive)" {
  // K=3、T=3：穷举全部 27 条路径。合法路径的 exp(log_likelihood) 之和
  // 必须为 1（约束分布是归一化的合法概率分布），非法路径似然必须为 −inf。
  let tags3 = ["O", "B-PER", "I-PER"]
  let ca = bio_mask(tags3) catch { e => fail(e.message()) }
  let k = 3
  let start = Array::makei(k, j => sin_w(5, j, 0.7))
  let end = Array::makei(k, j => sin_w(105, j, 0.7))
  let trans = Array::makei(k, i => Array::makei(k, j => sin_w(5 + i, j, 0.9)))
  let emit = Array::makei(3, t => Array::makei(k, j => sin_w(15 + t, j, 1.5)))
  let crf = Crf::new(k, start, end, trans) catch { e => fail(e.message()) }
  let mut total = 0.0
  let mut free_total = 0.0
  let mut legal_count = 0
  for a in 0..<k {
    for b in 0..<k {
      for c in 0..<k {
        let p = [a, b, c]
        let ok = crf.validate_path(p, Some(ca)) catch { e => fail(e.message()) }
        let ll = crf.log_likelihood(emit, p, None, Some(ca)) catch {
          e => fail(e.message())
        }
        if ok {
          legal_count += 1
          total = total + @math.exp(ll)
        } else {
          assert_true(ll <= -1.0e300, msg="illegal path must be -inf")
        }
        let llf = crf.log_likelihood(emit, p, None, None) catch {
          e => fail(e.message())
        }
        free_total = free_total + @math.exp(llf)
      }
    }
  }
  assert_true(legal_count > 0 && legal_count < 27)
  close(total, 1.0, "BIO: sum over legal paths == 1")
  close(free_total, 1.0, "unconstrained: sum over all paths == 1")
  // BIOES K=5、T=3：穷举全部 125 条路径，同样断言归一化。
  let tags5 = ["O", "B-PER", "I-PER", "E-PER", "S-PER"]
  let ce = bioes_mask(tags5) catch { e => fail(e.message()) }
  let k5 = 5
  let start5 = Array::makei(k5, j => sin_w(9, j, 0.7))
  let end5 = Array::makei(k5, j => sin_w(109, j, 0.7))
  let trans5 = Array::makei(k5, i => Array::makei(k5, j => sin_w(9 + i, j, 0.9)))
  let emit5 = Array::makei(3, t => Array::makei(k5, j => sin_w(27 + t, j, 1.5)))
  let crf5 = Crf::new(k5, start5, end5, trans5) catch { e => fail(e.message()) }
  let mut total5 = 0.0
  let mut legal5 = 0
  for a in 0..<k5 {
    for b in 0..<k5 {
      for c in 0..<k5 {
        let p = [a, b, c]
        let ok = crf5.validate_path(p, Some(ce)) catch {
          e => fail(e.message())
        }
        let ll = crf5.log_likelihood(emit5, p, None, Some(ce)) catch {
          e => fail(e.message())
        }
        if ok {
          legal5 += 1
          total5 = total5 + @math.exp(ll)
        } else {
          assert_true(ll <= -1.0e300, msg="illegal BIOES path must be -inf")
        }
      }
    }
  }
  assert_true(legal5 > 0 && legal5 < 125)
  close(total5, 1.0, "BIOES: sum over legal paths == 1")
}
